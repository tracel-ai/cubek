//! One gated product as its launches read it ([`GatedProductCall`]).

use crate::kernels::{
    GateActivation, GatedEpilogue, GatedOutputFormat, GatedProductKey, GatedProductProblem,
    GatedQuantizedOutput, GatedSink,
};
use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind, UIntKind};
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::Decline;
use cubecl::tile::layout::ElemAlignment;
use cubek_matmul::kernels::tensor::{PlainTensor, StoredTensor};
use cubek_matmul::kernels::{
    GATED_HALF_MISSHAPEN, MatmulKey, MatmulReading, MatmulRegionOutput, MatmulTensors,
    OperandLayout, OperandMetadata,
};
use cubek_microkernel::matmul::MatmulDestination;
use cubek_std::Hardware;
use cubek_std::layout::ColumnRoles;
use cubek_std::matmul_dimensions::{K, M, N};
use cubek_std::tune_key::LineAlignment;

/// What should hold of a gated call, and every launch of it is [`Broken`](Decline::Broken)
/// without.
pub const GATED_CALL_MISSTATED: Decline = Decline::Broken {
    condition: "a gated call's output element matches its output",
    cause: None,
};

/// What should hold of `amax` when bound on a gated call.
pub const GATED_AMAX_MISSTATED: Decline = Decline::Broken {
    condition: "amax must be a 4-byte aligned f32 or u32 buffer holding at least one 32-bit word",
    cause: None,
};

/// Where a gated product writes its output: either a float `half` buffer (optionally recording
/// its maximum magnitude in `amax`), or buffers quantized under a scheme in registers.
#[expect(
    clippy::large_enum_variant,
    reason = "stack-local launch call argument; boxing would add a heap allocation per launch"
)]
#[derive(Clone)]
pub enum GatedOutput {
    /// Float `[rows, n / 2]` half, with an optional 1-word `f32`/`u32` `amax` reduction buffer.
    Half {
        half: TensorHandle,
        amax: Option<TensorHandle>,
    },
    /// Packed words, block-scale words and a scale over the whole tensor derived from a
    /// calibration bound, quantized under a scheme.
    Quantized(GatedQuantizedOutput),
}

/// One gated product as a launch reads it: the activation (`lhs`) and paired gate/up weight
/// (`rhs`), the product's output element, and the output it writes.
///
/// # Assumptions
///
/// - Under [`GatedOutput::Half`], when `amax` is `Some`, it names a 4-byte aligned `f32` or `u32`
///   buffer holding at least one usable 32-bit word, initialized to the bit-pattern of a
///   non-negative `f32` (typically `0` for `0.0f32`), and disjoint from `half`.
/// - Under [`GatedOutput::Quantized`], `out_words`, `out_scales`, `out_global_scale`, and `bound`
///   are pairwise disjoint device buffers.
/// - Callers that race multiple settings on the same `GatedProductCall` reset `amax` between runs
///   if they read it afterwards, because each launch atomically raises `amax[0]`.
#[derive(Clone)]
pub struct GatedProductCall {
    pub client: Client,
    pub hw: Hardware,
    pub lhs: StoredTensor,
    pub rhs: StoredTensor,
    pub out: ElemType,
    pub output: GatedOutput,
}

impl GatedProductCall {
    /// The sink this call drains into, read off whether it records `amax`, the kind of its
    /// output and, for a quantized one, its scheme and its layout's order.
    ///
    /// # Errors
    ///
    /// [`GATED_SCHEME_UNSERVED`](crate::kernels::GATED_SCHEME_UNSERVED) where the output is
    /// quantized under a scheme other than NVFP4.
    pub fn sink(&self) -> Result<GatedSink, Decline> {
        match &self.output {
            GatedOutput::Half { amax, .. } => GatedSink::of_silu_gate(amax.is_some(), None),
            GatedOutput::Quantized(quantized) => GatedSink::of_silu_gate(
                false,
                Some((&quantized.scheme, quantized.layout.to_quantized_layout())),
            ),
        }
    }

    /// Logical `[rows, cols]` shape of the gated output.
    ///
    /// # Assumptions
    ///
    /// - Under [`GatedOutput::Half`], `half` has rank `>= 2`.
    ///
    /// # Guarantees
    ///
    /// - Returns `[rows, cols]` of the logical gated output matrix.
    ///
    /// # Panics
    ///
    /// - If `self.output` is [`GatedOutput::Half`] and `half.shape().len() < 2`.
    pub fn output_shape(&self) -> [usize; 2] {
        match &self.output {
            GatedOutput::Half { half, .. } => [half.shape()[0], half.shape()[1]],
            GatedOutput::Quantized(quantized) => {
                [quantized.layout.rows(), quantized.layout.n_half()]
            }
        }
    }

    /// The key a caller measures the gated product under.
    ///
    /// # Errors
    ///
    /// As [`sink`](Self::sink).
    pub fn key(&self) -> Result<GatedProductKey, Decline> {
        let sink = self.sink()?;
        let lhs_meta = self.lhs.logical_meta([M, K]);
        let rhs_meta = self.rhs.logical_meta([K, N]);
        let (half_align, half_start_bytes) = match &self.output {
            GatedOutput::Half { half, .. } => {
                let half = PlainTensor::from_handle(half.clone());
                let align = LineAlignment::of(
                    half.elem_alignment(),
                    ElemAlignment::at_start(half.start_bytes(), half.elem().size()),
                );
                (Some(align), half.start_bytes())
            }
            GatedOutput::Quantized(_) => (None, 0),
        };
        let product = MatmulKey::from_metadata(
            self.out,
            OperandMetadata {
                meta: &lhs_meta,
                kind: self.lhs.kind(),
                elem: self.lhs.logical_elem(),
                start_bytes: self.lhs.values().start_bytes(),
            },
            OperandMetadata {
                meta: &rhs_meta,
                kind: self.rhs.kind(),
                elem: self.rhs.logical_elem(),
                start_bytes: self.rhs.values().start_bytes(),
            },
            OperandLayout::Along(N),
            half_align,
            half_start_bytes,
            MatmulDestination::Buffer,
            MatmulReading::AsStored,
            false,
            None,
        );
        Ok(GatedProductKey { product, sink })
    }

    /// The tensors a launch binds: the product's inputs, each cube's Region of it handed to the
    /// destination ([`MatmulTensors::for_region`] or [`MatmulTensors::for_region_unbound`]).
    ///
    /// # Errors
    ///
    /// As [`sink`](Self::sink), before anything else; [`GATED_CALL_MISSTATED`] where the call's
    /// output element is incompatible with its output; [`GATED_AMAX_MISSTATED`] where `amax` is
    /// invalid; for a quantized output, as
    /// [`Nvfp4LayoutSpec::validate`](crate::kernels::Nvfp4LayoutSpec::validate) and
    /// [`GatedQuantizedOutput::validate_handles`], and [`GATED_HALF_MISSHAPEN`] where its layout's
    /// shape is not the product's; as [`MatmulTensors::for_region`] or
    /// [`MatmulTensors::for_region_unbound`].
    pub fn tensors(&self) -> Result<MatmulTensors<MatmulRegionOutput>, Decline> {
        self.sink()?;
        self.served_tensors()
    }

    /// The problem the call states, which every setting prepares against.
    ///
    /// # Errors
    ///
    /// As [`tensors`](Self::tensors).
    pub fn problem(&self) -> Result<GatedProductProblem, Decline> {
        let product = self.tensors()?.problem();
        let (amax, output) = match &self.output {
            GatedOutput::Half { half, amax } => (amax.is_some(), Self::to_float_format(half)),
            GatedOutput::Quantized(quantized) => (
                false,
                GatedOutputFormat::Quantized {
                    scheme: quantized.scheme,
                    layout: quantized.layout.to_quantized_layout(),
                },
            ),
        };
        Ok(GatedProductProblem {
            product,
            epilogue: GatedEpilogue {
                activation: GateActivation::Silu,
                amax,
                output,
            },
        })
    }
}

impl GatedProductCall {
    /// [`tensors`](Self::tensors) of a call whose [`sink`](Self::sink) its caller found served:
    /// it reads the quantized output's scheme no more.
    pub(crate) fn served_tensors(&self) -> Result<MatmulTensors<MatmulRegionOutput>, Decline> {
        match &self.output {
            GatedOutput::Half { half, amax } => self.half_tensors(half, amax.as_ref()),
            GatedOutput::Quantized(quantized) => self.quantized_tensors(quantized),
        }
    }

    fn half_tensors(
        &self,
        half: &TensorHandle,
        amax: Option<&TensorHandle>,
    ) -> Result<MatmulTensors<MatmulRegionOutput>, Decline> {
        if let Some(amax) = amax {
            Self::validate_amax_handle(amax)?;
        }
        let half = PlainTensor::from_handle(half.clone());
        if self.out != half.elem() {
            return Err(GATED_CALL_MISSTATED);
        }
        MatmulTensors::for_region(
            &self.client,
            self.lhs.clone(),
            self.rhs.clone(),
            ColumnRoles::Pairs,
            half,
        )
    }

    fn quantized_tensors(
        &self,
        quantized: &GatedQuantizedOutput,
    ) -> Result<MatmulTensors<MatmulRegionOutput>, Decline> {
        quantized.layout.validate()?;
        quantized.validate_handles()?;
        let valid_out = matches!(
            self.out,
            ElemType::Float(FloatKind::F32 | FloatKind::F16 | FloatKind::BF16)
        );
        if !valid_out {
            return Err(GATED_CALL_MISSTATED);
        }
        let tensors = MatmulTensors::for_region_unbound(
            &self.client,
            self.lhs.clone(),
            self.rhs.clone(),
            ColumnRoles::Pairs,
            self.out,
        )?;
        let [rows, columns] = tensors.out().shape;
        if quantized.layout.rows() != rows || quantized.layout.n_half() != columns {
            return Err(GATED_HALF_MISSHAPEN);
        }
        Ok(tensors)
    }

    fn to_float_format(half: &TensorHandle) -> GatedOutputFormat {
        let half = PlainTensor::from_handle(half.clone());
        GatedOutputFormat::Float {
            alignment: half.elem_alignment(),
            start_bytes: half.start_bytes(),
        }
    }

    fn validate_amax_handle(amax: &TensorHandle) -> Result<(), Decline> {
        let valid_dtype = matches!(
            amax.dtype,
            ElemType::Float(FloatKind::F32) | ElemType::UInt(UIntKind::U32)
        );
        let elements: usize = amax.shape().iter().product();
        let word_bytes = core::mem::size_of::<u32>() as u64;
        if !valid_dtype
            || elements == 0
            || !GatedQuantizedOutput::handle_fits(&amax.handle, word_bytes, word_bytes)
        {
            return Err(GATED_AMAX_MISSTATED);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{
        BoundElement, GATED_NVFP4_LAYOUT_UNSERVED, GATED_SCHEME_UNSERVED, Nvfp4LayoutSpec,
    };
    use cubecl::ir::IntKind;
    use cubecl::quant::scheme::QuantScheme;
    use cubecl::zspace::{Shape, Strides};
    use cubek_std::layout::tile_order;

    const F16: ElemType = ElemType::Float(FloatKind::F16);

    fn handle_with(
        bytes: usize,
        shape: Shape,
        dtype: ElemType,
        offset_start: Option<u64>,
        offset_end: Option<u64>,
    ) -> TensorHandle {
        let client = cubecl::test_device().client();
        let mut handle = client.empty(bytes);
        handle.offset_start = offset_start;
        handle.offset_end = offset_end;
        let strides = Strides::from(vec![1; shape.rank()]);
        TensorHandle::new(handle, shape, strides, dtype)
    }

    #[test]
    fn validate_amax_accepts_f32_and_u32_word() {
        let f32_word = handle_with(
            4,
            Shape::from([1]),
            ElemType::Float(FloatKind::F32),
            None,
            None,
        );
        let u32_word = handle_with(
            4,
            Shape::from([1]),
            ElemType::UInt(UIntKind::U32),
            None,
            None,
        );
        assert!(GatedProductCall::validate_amax_handle(&f32_word).is_ok());
        assert!(GatedProductCall::validate_amax_handle(&u32_word).is_ok());
    }

    #[test]
    fn validate_amax_rejects_non_32bit_dtype() {
        let f16_word = handle_with(
            4,
            Shape::from([1]),
            ElemType::Float(FloatKind::F16),
            None,
            None,
        );
        let err =
            GatedProductCall::validate_amax_handle(&f16_word).expect_err("f16 should decline");
        assert_eq!(err, GATED_AMAX_MISSTATED);
    }

    #[test]
    fn validate_amax_rejects_empty_shape() {
        let empty = handle_with(
            4,
            Shape::from([0]),
            ElemType::Float(FloatKind::F32),
            None,
            None,
        );
        let err = GatedProductCall::validate_amax_handle(&empty).expect_err("empty should decline");
        assert_eq!(err, GATED_AMAX_MISSTATED);
    }

    #[test]
    fn validate_amax_rejects_sliced_handle_with_too_few_usable_bytes() {
        // Backing allocation is >= 8 bytes, but offset_start leaves 0 usable bytes.
        let client = cubecl::test_device().client();
        let mut handle = client.empty(8);
        let used = handle.size_in_used();
        handle.offset_start = Some(used);
        let sliced = TensorHandle::new(
            handle,
            Shape::from([1]),
            Strides::from([1]),
            ElemType::Float(FloatKind::F32),
        );
        let err = GatedProductCall::validate_amax_handle(&sliced)
            .expect_err("sliced handle with 0 usable bytes should decline");
        assert_eq!(err, GATED_AMAX_MISSTATED);
    }

    #[test]
    fn validate_amax_rejects_misaligned_offset() {
        let misaligned = handle_with(
            8,
            Shape::from([1]),
            ElemType::Float(FloatKind::F32),
            Some(2),
            None,
        );
        let err = GatedProductCall::validate_amax_handle(&misaligned)
            .expect_err("2-byte offset should decline");
        assert_eq!(err, GATED_AMAX_MISSTATED);
    }

    /// A row-major `[rows, columns]` `f16` matrix on the test device.
    fn matrix([rows, columns]: [usize; 2]) -> TensorHandle {
        let client = cubecl::test_device().client();
        let handle = client.empty(rows * columns * F16.size());
        TensorHandle::new(
            handle,
            Shape::from([rows, columns]),
            Strides::from([columns, 1]),
            F16,
        )
    }

    /// A call of a plain `[64, 256]` activation against a plain `[256, 512]` weight that writes
    /// `output`: its sink and its key read no weight's tile order.
    fn call_writing(output: GatedOutput) -> GatedProductCall {
        let client = cubecl::test_device().client();
        let plain = |shape| StoredTensor::plain(PlainTensor::from_handle(matrix(shape)));
        GatedProductCall {
            hw: Hardware::from_client(&client),
            client,
            lhs: plain([64, 256]),
            rhs: plain([256, 512]),
            out: F16,
            output,
        }
    }

    /// A `[64, 256]` half, recording `amax` in a word of its own where asked.
    fn half_output(amax: bool) -> GatedOutput {
        let word = || {
            let f32 = ElemType::Float(FloatKind::F32);
            handle_with(4, Shape::from([1]), f32, None, None)
        };
        GatedOutput::Half {
            half: matrix([64, 256]),
            amax: amax.then(word),
        }
    }

    /// An output quantized under `scheme` and laid out as `layout`, whose buffers hold the layout
    /// and whose bound is an `f32`.
    fn quantized_output(scheme: QuantScheme, layout: Nvfp4LayoutSpec) -> GatedOutput {
        let client = cubecl::test_device().client();
        let words = layout.min_words().expect("the layout counts its words");
        let scales = layout
            .min_scale_words()
            .expect("the layout counts its scales");
        GatedOutput::Quantized(GatedQuantizedOutput {
            scheme,
            out_words: client.empty(words * 4),
            out_words_len: words,
            out_scales: client.empty(scales * 4),
            out_scales_len: scales,
            out_global_scale: client.empty(4),
            bound: client.empty(4),
            bound_elem: BoundElement::F32,
            layout,
        })
    }

    /// The `[64, 256]` output in tiles of 128 columns by 16 rows, its strips packed.
    fn tile_order_layout() -> Nvfp4LayoutSpec {
        Nvfp4LayoutSpec::TileOrder {
            rows: 64,
            n_half: 256,
            tile_k: 128,
            tile_rows: 16,
            strip_words: 2 * 16 * 16,
            strip_scale_words: 2 * 16 * 2,
        }
    }

    /// Each output a call can write, with the sink it drains into.
    fn outputs_and_sinks() -> [(GatedOutput, GatedSink); 4] {
        let nvfp4 = QuantScheme::nvfp4();
        [
            (half_output(false), GatedSink::Swiglu),
            (half_output(true), GatedSink::SwigluAmax),
            (
                quantized_output(nvfp4, Nvfp4LayoutSpec::dense_rows(64, 256)),
                GatedSink::SwigluNvfp4Rows,
            ),
            (
                quantized_output(nvfp4, tile_order_layout()),
                GatedSink::SwigluNvfp4TileOrder {
                    tile_k: 128,
                    tile_rows: 16,
                },
            ),
        ]
    }

    /// The output of the Rows layout, quantized under the tile order's row scheme: the same bytes
    /// in `u32` words, under another scheme than NVFP4.
    fn output_under_another_scheme() -> GatedOutput {
        quantized_output(
            tile_order::nvfp4_row_scheme(),
            Nvfp4LayoutSpec::dense_rows(64, 256),
        )
    }

    /// A float output's sink names whether it records `amax`, and an NVFP4 output's its layout.
    #[test]
    fn the_sink_names_amax_and_the_quantized_layout() {
        for (output, sink) in outputs_and_sinks() {
            assert_eq!(call_writing(output).sink(), Ok(sink));
        }
    }

    #[test]
    fn a_call_quantized_under_another_scheme_has_no_sink() {
        let call = call_writing(output_under_another_scheme());
        assert_eq!(call.sink(), Err(GATED_SCHEME_UNSERVED));
    }

    #[test]
    fn the_key_names_the_sink() {
        for (output, sink) in outputs_and_sinks() {
            let key = call_writing(output).key().expect("a served call has a key");
            assert_eq!(key.sink, sink);
        }
    }

    #[test]
    fn a_call_quantized_under_another_scheme_has_no_key() {
        let call = call_writing(output_under_another_scheme());
        assert_eq!(call.key(), Err(GATED_SCHEME_UNSERVED));
    }

    /// The tensors decline a call quantized under another scheme before they check its layout,
    /// its buffers or its output element: under NVFP4, the same call declines its layout.
    #[test]
    fn the_tensors_decline_another_scheme_before_any_nvfp4_check() {
        let misstated = |scheme| {
            let layout = Nvfp4LayoutSpec::dense_rows(64, 96);
            let GatedOutput::Quantized(mut output) = quantized_output(scheme, layout) else {
                unreachable!("quantized_output builds a quantized output");
            };
            output.out_words_len = 0;
            GatedProductCall {
                out: ElemType::Int(IntKind::I32),
                ..call_writing(GatedOutput::Quantized(output))
            }
        };
        let declines = [tile_order::nvfp4_row_scheme(), QuantScheme::nvfp4()]
            .map(|scheme| misstated(scheme).tensors().err());
        assert_eq!(
            declines,
            [
                Some(GATED_SCHEME_UNSERVED),
                Some(GATED_NVFP4_LAYOUT_UNSERVED)
            ]
        );
    }

    #[test]
    fn the_problem_of_a_call_quantized_under_another_scheme_is_declined() {
        let call = call_writing(output_under_another_scheme());
        assert_eq!(call.problem(), Err(GATED_SCHEME_UNSERVED));
    }
}
