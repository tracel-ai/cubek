//! One gated product as its launches read it ([`GatedProductCall`]).

use crate::kernels::{GatedNvfp4Output, GatedProductKey, GatedProductProblem, GatedSink};
use cubecl::ir::{ElemType, FloatKind, UIntKind};
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::Decline;
use cubecl::tile::layout::ElemAlignment;
use cubek_matmul::kernels::plan::MatmulCall;
use cubek_matmul::kernels::tensor::PlainTensor;
use cubek_matmul::kernels::{GATED_HALF_MISSHAPEN, MatmulRegionOutput, MatmulTensors};
use cubek_std::layout::ColumnRoles;

/// What should hold of a gated call, and every launch of it is [`Broken`](Decline::Broken)
/// without.
pub const GATED_CALL_MISSTATED: Decline = Decline::Broken {
    condition: "a gated call's product names no destination of its own, and its output element matches its output",
    cause: None,
};

/// What should hold of `amax` when bound on a gated call.
pub const GATED_AMAX_MISSTATED: Decline = Decline::Broken {
    condition: "amax must be a 4-byte aligned f32 or u32 buffer holding at least one 32-bit word",
    cause: None,
};

/// Where a gated product writes its output: either a float `half` buffer (optionally recording
/// its maximum magnitude in `amax`), or packed NVFP4 buffers quantized in registers.
#[expect(
    clippy::large_enum_variant,
    reason = "stack-local launch call argument; boxing would add a heap allocation per launch"
)]
#[derive(Clone)]
#[allow(clippy::large_enum_variant)]
pub enum GatedOutput {
    /// Float `[rows, n / 2]` half, with an optional 1-word `f32`/`u32` `amax` reduction buffer.
    Half {
        half: TensorHandle,
        amax: Option<TensorHandle>,
    },
    /// Packed NVFP4 words, `ue4m3` block-scale words, and `f32` per-tensor scale derived from a
    /// calibration bound.
    Nvfp4(GatedNvfp4Output),
}

/// One gated product as a launch reads it: the plain product's call, whose `destination` is
/// `None`, over a weight whose columns hold a gate and an up in pairs, and the output it writes.
///
/// # Assumptions
///
/// - Under [`GatedOutput::Half`], when `amax` is `Some`, it names a 4-byte aligned `f32` or `u32`
///   buffer holding at least one usable 32-bit word, initialized to the bit-pattern of a
///   non-negative `f32` (typically `0` for `0.0f32`), and disjoint from `half`.
/// - Under [`GatedOutput::Nvfp4`], `out_words`, `out_scales`, `out_global_scale`, and `bound` are
///   pairwise disjoint device buffers.
/// - Callers that race multiple settings on the same `GatedProductCall` reset `amax` between runs
///   if they read it afterwards, because each launch atomically raises `amax[0]`.
#[derive(Clone)]
pub struct GatedProductCall {
    pub product: MatmulCall,
    pub output: GatedOutput,
}

impl GatedProductCall {
    /// What sink mode this call asks for.
    pub fn sink(&self) -> GatedSink {
        match &self.output {
            GatedOutput::Half { amax: Some(_), .. } => GatedSink::SwigluAmax,
            GatedOutput::Half { amax: None, .. } => GatedSink::Swiglu,
            GatedOutput::Nvfp4(nvfp4) => nvfp4.layout.sink(),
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
            GatedOutput::Nvfp4(nvfp4) => [nvfp4.layout.rows(), nvfp4.layout.n_half()],
        }
    }

    /// The key a caller measures the gated product under.
    pub fn key(&self) -> GatedProductKey {
        GatedProductKey {
            product: self.product.key(),
            sink: self.sink(),
        }
    }

    /// The tensors a launch binds: the product's inputs, each cube's Region of it handed to the
    /// destination ([`MatmulTensors::for_region`] or [`MatmulTensors::for_region_unbound`]).
    ///
    /// # Errors
    ///
    /// [`GATED_CALL_MISSTATED`] where the product names a destination or an incompatible element;
    /// [`GATED_AMAX_MISSTATED`] where `amax` is invalid; as [`MatmulTensors::for_region`] or
    /// [`MatmulTensors::for_region_unbound`].
    pub fn tensors(&self) -> Result<MatmulTensors<MatmulRegionOutput>, Decline> {
        match &self.output {
            GatedOutput::Half { half, amax } => self.half_tensors(half, amax.as_ref()),
            GatedOutput::Nvfp4(nvfp4) => self.nvfp4_tensors(nvfp4),
        }
    }

    /// The problem the call states, which every setting prepares against.
    ///
    /// # Errors
    ///
    /// As [`tensors`](Self::tensors).
    pub fn problem(&self) -> Result<GatedProductProblem, Decline> {
        let product = self.tensors()?.problem();
        let (half_alignment, half_start_bytes) = match &self.output {
            GatedOutput::Half { half, .. } => Self::half_alignment(half),
            GatedOutput::Nvfp4(_) => (ElemAlignment::dense_rows(1), 0),
        };
        Ok(GatedProductProblem {
            product,
            half_alignment,
            half_start_bytes,
            sink: self.sink(),
        })
    }
}

impl GatedProductCall {
    fn half_tensors(
        &self,
        half: &TensorHandle,
        amax: Option<&TensorHandle>,
    ) -> Result<MatmulTensors<MatmulRegionOutput>, Decline> {
        if let Some(amax) = amax {
            Self::validate_amax_handle(amax)?;
        }
        let half = PlainTensor::of_handle(half.clone());
        if self.product.destination.is_some() || self.product.out != half.elem {
            return Err(GATED_CALL_MISSTATED);
        }
        MatmulTensors::for_region(
            &self.product.client,
            self.product.lhs.tensor.clone(),
            self.product.rhs.tensor.clone(),
            ColumnRoles::Pairs,
            half,
        )
    }

    fn nvfp4_tensors(
        &self,
        nvfp4: &GatedNvfp4Output,
    ) -> Result<MatmulTensors<MatmulRegionOutput>, Decline> {
        nvfp4.layout.validate()?;
        nvfp4.validate_handles()?;
        let valid_out = matches!(
            self.product.out,
            ElemType::Float(FloatKind::F32 | FloatKind::F16 | FloatKind::BF16)
        );
        if self.product.destination.is_some() || !valid_out {
            return Err(GATED_CALL_MISSTATED);
        }
        let tensors = MatmulTensors::for_region_unbound(
            &self.product.client,
            self.product.lhs.tensor.clone(),
            self.product.rhs.tensor.clone(),
            ColumnRoles::Pairs,
            self.product.out,
        )?;
        let [rows, columns] = tensors.out().shape;
        if nvfp4.layout.rows() != rows || nvfp4.layout.n_half() != columns {
            return Err(GATED_HALF_MISSHAPEN);
        }
        Ok(tensors)
    }

    fn half_alignment(half: &TensorHandle) -> (ElemAlignment, u64) {
        let half = PlainTensor::of_handle(half.clone());
        (ElemAlignment::from(&half.binding), half.start_bytes())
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
            || !super::nvfp4::handle_fits(&amax.handle, word_bytes, word_bytes)
        {
            return Err(GATED_AMAX_MISSTATED);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::zspace::{Shape, Strides};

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
}
