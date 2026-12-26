//! Composable problem descriptions for symmetric quantization ([`QuantizeProblem`]),
//! dequantization ([`DequantizeProblem`]), and tiled 2-D dequantization
//! ([`DequantizeTiledProblem`]).

use alloc::format;

use cubecl::features::TypeUsage;
use cubecl::ir::{ElemType, FloatKind, UIntKind};
use cubecl::prelude::*;
use cubecl::tile::Dimension;
use cubecl::tile::launch::{Decline, StoredTileOperand};
use cubek_compose::problem::MapOp;
use cubek_compose::settings::{ScopeSettings, UnitCompositionSettings};
use cubek_compose::{
    Composable, CompositionRecorder, KernelOperandsLaunch, LaunchOperands, PreparedLaunch,
    RawOutputsLaunch, RawTensorLaunch, VoidDestination,
};
use cubek_std::Hardware;
use cubek_std::matmul_dimensions::{M, N};
use cubek_std::operand::OperandBindingSpec;

use crate::scheme::{BlockSize, QuantScheme};

/// Logical 1-D work-item dimension shared by unit-scope quantization and dequantization stages.
pub const WORK: Dimension = Dimension(0);

/// Symmetric quantization problem over `work_items` vector/word units, writing quantized values,
/// rounded-up inner scales, and (for two-level schemes) copied coarser scales.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuantizeProblem {
    /// Total logical work items covered by the launch grid.
    pub work_items: usize,
    /// Input floating-point element type.
    pub input_elem: ElemType,
    /// Inner scale storage element type.
    pub scale_elem: ElemType,
    /// Quantized output values storage element type.
    pub output_elem: ElemType,
    /// Target quantization scheme (1- or 2-level, native or packed `u32`).
    pub scheme: QuantScheme,
    /// Whether a coarser second scale level accompanies the inner level.
    pub has_coarser: bool,
}

impl Composable for QuantizeProblem {
    #[inline]
    fn describe(&self, recorder: &mut CompositionRecorder) {
        recorder.dims(&[(WORK, self.work_items)]);
        let x = recorder.input(&[WORK]);
        let scale_in = recorder.input(&[WORK]);
        let op = MapOp::QuantizeTo {
            target_scheme: self.scheme,
        };
        let (q_out, scale_out) = if self.has_coarser {
            let c_in = recorder.input(&[WORK]);
            let q_out = recorder.map(op, &[x, scale_in, c_in]);
            let scale_out = recorder.map(MapOp::RoundScaleUp, &[scale_in]);
            let c_out = recorder.map(MapOp::Identity, &[c_in]);
            recorder.output(q_out).output(scale_out).output(c_out);
            let f32_elem = ElemType::Float(FloatKind::F32);
            recorder.bind_plain(c_in, f32_elem);
            recorder.bind_plain(c_out, f32_elem);
            (q_out, scale_out)
        } else {
            let q_out = recorder.map(op, &[x, scale_in]);
            let scale_out = recorder.map(MapOp::RoundScaleUp, &[scale_in]);
            recorder.output(q_out).output(scale_out);
            (q_out, scale_out)
        };
        recorder.dynamic(&[WORK]);
        recorder.bind_plain(x, self.input_elem);
        recorder.bind_plain(scale_in, self.input_elem);
        recorder.bind(OperandBindingSpec::stored(
            q_out,
            self.output_elem,
            self.scheme,
        ));
        recorder.bind_plain(scale_out, self.scale_elem);
    }
}

/// Symmetric dequantization problem over `work_items` vector/word units reconstructing stored
/// quantized values under 1- or 2-level scales into floating-point output elements.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DequantizeProblem {
    /// Total logical work items covered by the launch grid.
    pub work_items: usize,
    /// Quantized input values storage element type.
    pub input_elem: ElemType,
    /// Inner scale storage element type.
    pub scale_elem: ElemType,
    /// Output floating-point element type.
    pub output_elem: ElemType,
    /// Source quantization scheme (1- or 2-level, native or packed `u32`).
    pub scheme: QuantScheme,
    /// Whether a coarser second scale level accompanies the inner level.
    pub has_coarser: bool,
}

impl Composable for DequantizeProblem {
    #[inline]
    fn describe(&self, recorder: &mut CompositionRecorder) {
        recorder.dims(&[(WORK, self.work_items)]);
        let q_in = recorder.input(&[WORK]);
        let scale_in = recorder.input(&[WORK]);
        let out = if self.has_coarser {
            let c_in = recorder.input(&[WORK]);
            recorder.bind_plain(c_in, ElemType::Float(FloatKind::F32));
            recorder.map(MapOp::Cast, &[q_in, scale_in, c_in])
        } else {
            recorder.map(MapOp::Cast, &[q_in, scale_in])
        };

        recorder.output(out).dynamic(&[WORK]);
        recorder.bind(OperandBindingSpec::stored(
            q_in,
            self.input_elem,
            self.scheme,
        ));
        recorder.bind_plain(scale_in, self.scale_elem);
        recorder.bind_plain(out, self.output_elem);
    }
}

/// 2-D `[M, N]` tiled dequantization problem decoding natively stored 8-bit per-tensor
/// `f32`-scaled quantized words directly into a floating-point matrix via `Tile::dequantize_from`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DequantizeTiledProblem {
    /// Matrix row count.
    pub rows: usize,
    /// Matrix column count.
    pub cols: usize,
    /// Source native 8-bit per-tensor `f32`-scaled quantization scheme.
    pub scheme: QuantScheme,
    /// Output floating-point element type.
    pub output_elem: ElemType,
}

impl Composable for DequantizeTiledProblem {
    #[inline]
    fn describe(&self, recorder: &mut CompositionRecorder) {
        recorder.dims(&[(M, self.rows), (N, self.cols)]);
        let q_in = recorder.input(&[M, N]);
        let out = recorder.map(MapOp::Cast, &[q_in]);
        recorder.output(out);
        recorder.bind(OperandBindingSpec::stored(
            q_in,
            ElemType::UInt(UIntKind::U32),
            self.scheme,
        ));
        recorder.bind_plain(out, self.output_elem);
    }
}

/// Crate-private launcher unifying unit-scope quantization and dequantization validation and
/// composable dispatch.
pub(crate) struct UnitCodecLauncher;

impl UnitCodecLauncher {
    pub(crate) fn check_native_i8_conversion(client: &Client, scheme: &QuantScheme) {
        assert!(
            i8::supported_uses(client).contains(TypeUsage::Conversion),
            "{:?} is not supported for native quantization",
            scheme.value
        );
    }

    pub(crate) fn check_scale_ranks(
        values: &TensorBinding,
        scale: &TensorBinding,
        coarser: Option<&TensorBinding>,
        scheme: &QuantScheme,
    ) {
        for (level, binding) in scheme.levels().zip([Some(scale), coarser]) {
            if let Some(binding) = binding
                && level.size != BlockSize::TENSOR
            {
                assert_eq!(
                    binding.strides.len(),
                    values.shape.len(),
                    "a grid of scales should be bound on the values' axes"
                );
            }
        }
    }

    pub(crate) fn native_vector_size(
        client: &Client,
        scheme: &QuantScheme,
        input_elem: ElemType,
        output_elem: ElemType,
        input: &TensorBinding,
        output: &TensorBinding,
    ) -> usize {
        let candidates =
            client.io_optimized_vector_sizes(input_elem.size().max(output_elem.size()));
        crate::native_vector_size(
            candidates,
            scheme,
            &input.shape,
            &input.strides,
            &output.strides,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::result_large_err)]
    pub(crate) fn launch<P: Composable>(
        client: &Client,
        problem: &P,
        input: TensorBinding,
        input_elem: ElemType,
        in_vec: usize,
        scale: TensorBinding,
        scale_elem: ElemType,
        coarser: Option<TensorBinding>,
        f32_scalars: &[f32],
        raw_outputs: RawOutputsLaunch,
    ) -> Result<(), LaunchError> {
        let hw = Hardware::from_client(client);
        let settings = ScopeSettings::Unit(UnitCompositionSettings {
            units_per_cube_count: UnitCompositionSettings::DEFAULT
                .units_per_cube_count
                .min(hw.properties.hardware.max_units_per_cube.max(1)),
            ..UnitCompositionSettings::DEFAULT
        });
        let to_launch_error = |decline: Decline| LaunchError::Unknown {
            reason: format!("{decline:?}"),
            backtrace: cubecl_common::backtrace::BackTrace::capture(),
        };
        let prepared =
            PreparedLaunch::prepare_composable(&hw, problem, &settings).map_err(to_launch_error)?;
        let launcher = prepared.launcher(client).map_err(to_launch_error)?;
        let operands = KernelOperandsLaunch::three_raw_inputs_with_scalars(
            RawTensorLaunch::vectorized(input.into_tensor_arg(), input_elem, in_vec),
            Some(RawTensorLaunch::scalar(scale.into_tensor_arg(), scale_elem)),
            coarser.map(|c| RawTensorLaunch::f32(c.into_tensor_arg())),
            &[],
            f32_scalars,
        );
        prepared
            .execute_raw::<VoidDestination, StoredTileOperand>(
                client,
                LaunchOperands {
                    partitioning: launcher.partitioning_arg(),
                    operands,
                    elements: [f32::elem_type_native(); 4],
                    output_width_count: 1,
                },
                None,
                (),
                None,
                Some(raw_outputs),
                None,
            )
            .map_err(to_launch_error)
    }
}
