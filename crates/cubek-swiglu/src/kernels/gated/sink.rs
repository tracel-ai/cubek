//! Shared sink validation, specification, and operand construction for gated-product routines
//! ([`CubeStagedGatedProductRoutine`](super::CubeStagedGatedProductRoutine) and
//! [`CubeShuffleGatedProductRoutine`](super::CubeShuffleGatedProductRoutine)).

use crate::kernels::{
    GATED_NVFP4_BOX_N_UNALIGNED, GATED_NVFP4_LAYOUT_UNSERVED, GATED_NVFP4_NEEDS_E2M1_CONVERSION,
    GATED_NVFP4_NEEDS_E4M3_CONVERSION, GATED_NVFP4_OUT_ELEMENT_UNSERVED,
    GATED_NVFP4_PLANE_WIDTH_UNALIGNED, GATED_SCHEME_UNSERVED, GatedOutput, GatedOutputFormat,
    GatedProductCall, GatedProductProblem, GatedQuantizedLayout, GatedSink, GatedSwigluOperand,
    GatedSwigluSinkOperand, Nvfp4LayoutSpec,
};
use cubecl::features::{AtomicUsage, Plane, TypeUsage};
use cubecl::ir::{ElemType, FloatKind, Type, UIntKind};
use cubecl::quant::scheme::QuantScheme;
use cubecl::tile::launch::Decline;
use cubecl::tile::layout::ElemAlignment;
use cubek_matmul::kernels::{
    MatmulRegionBinding, MatmulRegionOutput, MatmulRegionSpec, MatmulTensors,
};
use cubek_microkernel::map::cube::{CubeRegionMapMicrokernel, CubeRegionNvfp4MapMicrokernel};
use cubek_microkernel::map::{
    MAX_MAP_INPUT_COUNT, MAX_MAP_STEP_COUNT, MapInputView, MapOperand, MapProgram, MapStep,
    MapStepOp,
};
use cubek_microkernel::row_store::Nvfp4Packing;
use cubek_std::Hardware;
use cubek_std::matmul_dimensions::S;
use cubek_std::microkernel::GlobalStream;
use cubek_std::routine::{Breakable, Grid};

/// Declined when the product's rows, by its roles, by one role's columns, count past `u32`, which
/// the gated launch indexes the product in, whatever its sink.
pub const GATED_PRODUCT_PAST_32_BITS: Decline = Decline::Unserved {
    why: "the gated product indexes its rows by every role's columns in u32, and this product holds more",
};

/// Selected gating microkernel for a gated-product routine blueprint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GatedSinkMicrokernel {
    /// Float-half gating (with optional `amax` reduction).
    Half(CubeRegionMapMicrokernel),
    /// Direct in-register SwiGLU + NVFP4 quantization.
    Nvfp4(CubeRegionNvfp4MapMicrokernel),
}

impl GatedSinkMicrokernel {
    /// What should hold of the call a gated launch is handed, and it is
    /// [`Broken`](Decline::Broken) without.
    pub(crate) const CALL_PREPARED: &'static str =
        "the call a gated launch is handed is the one whose problem its blueprint was prepared on";

    /// Declined when a float output records `amax` on a device without shared/global `Atomic<u32>`
    /// max.
    pub(crate) const AMAX_ATOMIC_UNSUPPORTED: Decline = Decline::Unserved {
        why: "fused SwiGLU amax requires shared and global u32 atomic max",
    };

    /// Returns the compile-time SwiGLU [`MapProgram`] reading gate (`S = 0`) and up (`S = 1`)
    /// from input operand `0`.
    pub(crate) const fn swiglu_program() -> MapProgram {
        let mut inputs = [MapInputView::UNUSED; MAX_MAP_INPUT_COUNT];
        inputs[0] = MapInputView {
            operand_index: 0,
            restricted_dim: Some((S, 0)),
        };
        inputs[1] = MapInputView {
            operand_index: 0,
            restricted_dim: Some((S, 1)),
        };
        let mut steps = [MapStep::UNUSED; MAX_MAP_STEP_COUNT];
        steps[0] = MapStep {
            op: MapStepOp::Silu,
            lhs: MapOperand::Input(0),
            rhs: MapOperand::Unused,
        };
        steps[1] = MapStep {
            op: MapStepOp::Mul,
            lhs: MapOperand::Step(0),
            rhs: MapOperand::Input(1),
        };
        MapProgram {
            input_count: 2,
            inputs,
            step_count: 2,
            steps,
            output_step_index: 1,
            has_scalar_input: false,
        }
    }

    /// Constructs the gating microkernel matching `output` and the product's `element`.
    pub(crate) fn for_output(output: &GatedOutputFormat, element: ElemType) -> Self {
        let program = Self::swiglu_program();
        match output {
            GatedOutputFormat::Float { .. } => {
                Self::Half(CubeRegionMapMicrokernel::new(element, program))
            }
            GatedOutputFormat::Quantized { .. } => {
                Self::Nvfp4(CubeRegionNvfp4MapMicrokernel::new(element, program))
            }
        }
    }

    /// Region specification passed into a region-handoff matmul's `prepare` so output alignment
    /// and any extra shared memory for `amax` are validated during preparation with zero
    /// post-prepare mutation. A quantized output binds no half, and states the narrowest width.
    pub(crate) fn region_spec(problem: &GatedProductProblem) -> MatmulRegionSpec {
        match problem.epilogue.output {
            GatedOutputFormat::Float {
                alignment,
                start_bytes,
            } => MatmulRegionSpec {
                output_alignment: alignment,
                output_start_bytes: start_bytes,
                extra_shared_memory_bytes: match problem.epilogue.amax {
                    false => 0,
                    true => CubeRegionMapMicrokernel::AMAX_SHARED_BYTES,
                },
            },
            GatedOutputFormat::Quantized { .. } => MatmulRegionSpec {
                output_alignment: ElemAlignment::ONE,
                output_start_bytes: 0,
                extra_shared_memory_bytes: 0,
            },
        }
    }

    /// The sink `problem` drains into, where the device and the problem serve it before the
    /// matmul is prepared: the product's size first, whatever the epilogue, then the epilogue's
    /// own causes, then what its output asks of the device and of the product's layout.
    pub(crate) fn check_support(
        hw: &Hardware,
        problem: &GatedProductProblem,
    ) -> Result<GatedSink, Decline> {
        let rows = problem.product.stated_rows;
        let cols = problem.product.n;
        let roles = problem.product.roles.count();
        if !Self::virtual_product_fits_u32(rows, roles, cols) {
            return Err(GATED_PRODUCT_PAST_32_BITS);
        }
        let sink = GatedSink::try_from(&problem.epilogue)?;
        Self::check_output_support(hw, problem)?;
        Ok(sink)
    }

    /// Validates post-prepare box width and plane width constraints for quantized NVFP4 outputs.
    pub(crate) fn check_nvfp4_prepared(
        output: &GatedOutputFormat,
        box_n_role: usize,
        grid: &Grid,
    ) -> Result<(), Decline> {
        let GatedOutputFormat::Quantized { scheme, .. } = output else {
            return Ok(());
        };
        let packing = Nvfp4Packing::try_from_scheme(scheme).ok_or(GATED_SCHEME_UNSERVED)?;
        if !box_n_role.is_multiple_of(packing.group_value_count()) {
            return Err(GATED_NVFP4_BOX_N_UNALIGNED);
        }
        let plane_width = grid.planes().width;
        let group_lanes = packing.group_lane_count();
        if plane_width < group_lanes || !plane_width.is_multiple_of(group_lanes) {
            return Err(GATED_NVFP4_PLANE_WIDTH_UNALIGNED);
        }
        Ok(())
    }

    /// Whether `rows * roles * cols` fits in `u32`, which the gated destination indexes in.
    pub(crate) fn virtual_product_fits_u32(rows: usize, roles: usize, cols: usize) -> bool {
        let elements = rows.checked_mul(roles).and_then(|v| v.checked_mul(cols));
        elements.and_then(|v| u32::try_from(v).ok()).is_some()
    }

    /// Bytes a run of `columns` output columns takes: the half's elements, or a quantized
    /// output's packed values with their block scales; `None` under a scheme no setting serves.
    pub(crate) fn output_run_bytes(
        output: &GatedOutputFormat,
        columns: usize,
        out_elem: ElemType,
    ) -> Option<usize> {
        match output {
            GatedOutputFormat::Float { .. } => Some(columns * out_elem.size()),
            GatedOutputFormat::Quantized { scheme, .. } => Nvfp4Packing::try_from_scheme(scheme)
                .map(|packing| packing.stored_bytes_of_value_count(columns)),
        }
    }

    /// Returns `stream` with its per-cube and total operand bytes scaled by `factor`.
    pub(crate) fn scaled_stream(stream: GlobalStream, factor: u64) -> GlobalStream {
        GlobalStream {
            bytes: stream.bytes * factor,
            run_bytes: stream.run_bytes,
            operand_bytes: stream
                .operand_bytes
                .map(|total| total.saturating_mul(factor)),
        }
    }

    /// Validates `call` against this prepared sink microkernel and `mode`, returning its served
    /// region tensors and logical output dimensions as `u32`.
    pub(crate) fn validate_launch(
        self,
        call: &GatedProductCall,
        mode: GatedSink,
    ) -> Result<(MatmulTensors<MatmulRegionOutput>, u32, u32), Decline> {
        let sink = call.sink().or_broken(Self::CALL_PREPARED)?;
        let sink_matches = matches!(
            (&call.output, self),
            (GatedOutput::Half { .. }, Self::Half(_)) | (GatedOutput::Quantized(_), Self::Nvfp4(_))
        );
        if sink != mode || !sink_matches {
            return Result::broken(Self::CALL_PREPARED);
        }
        let tensors = call.served_tensors().or_broken(Self::CALL_PREPARED)?;
        let [rows, cols] = call.output_shape();
        let (Ok(half_rows), Ok(half_cols)) = (u32::try_from(rows), u32::try_from(cols)) else {
            return Result::broken(Self::CALL_PREPARED);
        };
        let roles = tensors.out().roles.count();
        if !Self::virtual_product_fits_u32(rows, roles, cols) {
            return Result::broken(Self::CALL_PREPARED);
        }
        Ok((tensors, half_rows, half_cols))
    }

    /// Builds the [`GatedSwigluOperand`] passed to `GatedSwigluDestination` for a validated call
    /// and bound region.
    pub(crate) fn build_operand(
        self,
        call: &GatedProductCall,
        region: MatmulRegionBinding,
        half_rows: u32,
        half_cols: u32,
        box_rows: usize,
        box_cols: usize,
    ) -> GatedSwigluOperand {
        let sink = match (&call.output, self) {
            (GatedOutput::Half { amax, .. }, Self::Half(microkernel)) => half_sink_operand(
                region
                    .half
                    .expect("GatedOutput::Half binds the half tensor"),
                amax.as_ref(),
                microkernel,
            ),
            (GatedOutput::Quantized(quantized), Self::Nvfp4(microkernel)) => {
                GatedSwigluSinkOperand::Nvfp4 {
                    output: quantized.clone(),
                    microkernel,
                }
            }
            _ => unreachable!("validate_launch verified sink matches output"),
        };
        GatedSwigluOperand {
            sink,
            half_rows,
            half_cols,
            product: region.product,
            box_rows,
            box_cols,
        }
    }
}

impl GatedSinkMicrokernel {
    fn check_output_support(hw: &Hardware, problem: &GatedProductProblem) -> Result<(), Decline> {
        match problem.epilogue.output {
            GatedOutputFormat::Float { .. } => match problem.epilogue.amax {
                false => Ok(()),
                true => Self::check_amax_support(hw),
            },
            GatedOutputFormat::Quantized { scheme, layout } => {
                Self::check_nvfp4_support(hw, problem, &scheme, layout)
            }
        }
    }

    fn check_amax_support(hw: &Hardware) -> Result<(), Decline> {
        Self::check_plane_ops(hw)?;
        Self::check_amax_atomics(hw)
    }

    fn check_nvfp4_support(
        hw: &Hardware,
        problem: &GatedProductProblem,
        scheme: &QuantScheme,
        layout: GatedQuantizedLayout,
    ) -> Result<(), Decline> {
        let valid_out = matches!(
            problem.product.elements.out,
            ElemType::Float(FloatKind::F32 | FloatKind::F16 | FloatKind::BF16)
        );
        if !valid_out {
            return Err(GATED_NVFP4_OUT_ELEMENT_UNSERVED);
        }
        Self::check_plane_ops(hw)?;
        let has_e2m1 = hw
            .properties
            .features
            .type_usage(ElemType::Float(FloatKind::E2M1x2))
            .contains(TypeUsage::Conversion);
        let has_e4m3 = hw
            .properties
            .features
            .type_usage(ElemType::Float(FloatKind::E4M3))
            .contains(TypeUsage::Conversion);
        if !has_e2m1 {
            return Err(GATED_NVFP4_NEEDS_E2M1_CONVERSION);
        }
        if !has_e4m3 {
            return Err(GATED_NVFP4_NEEDS_E4M3_CONVERSION);
        }
        let n_half = problem.product.n;
        let packing = Nvfp4Packing::try_from_scheme(scheme).ok_or(GATED_SCHEME_UNSERVED)?;
        if n_half == 0 || !n_half.is_multiple_of(packing.group_value_count()) {
            return Err(GATED_NVFP4_LAYOUT_UNSERVED);
        }
        match layout {
            GatedQuantizedLayout::Rows => Ok(()),
            GatedQuantizedLayout::TileOrder { tile_k, tile_rows } => {
                Nvfp4LayoutSpec::validate_tile_order_dims(
                    problem.product.stated_rows,
                    n_half,
                    tile_k,
                    tile_rows,
                )
            }
        }
    }

    fn check_plane_ops(hw: &Hardware) -> Result<(), Decline> {
        if !hw.properties.features.plane.contains(Plane::Ops) {
            return Err(Decline::PlanesUnavailable);
        }
        Ok(())
    }

    fn check_amax_atomics(hw: &Hardware) -> Result<(), Decline> {
        let u32_atomic = Type::atomic(ElemType::UInt(UIntKind::U32));
        let has_global_max = hw
            .properties
            .atomic_type_usage(u32_atomic)
            .contains(AtomicUsage::MinMax);
        let has_shared_max = hw
            .properties
            .shared_atomic_type_usage(u32_atomic)
            .is_superset(AtomicUsage::LoadStore | AtomicUsage::MinMax);
        if !has_global_max || !has_shared_max {
            return Err(Self::AMAX_ATOMIC_UNSUPPORTED);
        }
        Ok(())
    }
}

fn half_sink_operand(
    half: cubecl::tile::TileTensorLaunch,
    amax: Option<&cubecl::std::tensor::TensorHandle>,
    microkernel: CubeRegionMapMicrokernel,
) -> GatedSwigluSinkOperand {
    let amax = amax.map(|handle| {
        // SAFETY: the launch's `call.served_tensors()` ran `validate_amax_handle()`, verifying
        // `handle` is 4-byte aligned and holds at least one 32-bit word.
        unsafe { cubecl::prelude::BufferArg::from_raw_parts(handle.handle.clone(), 1) }
    });
    GatedSwigluSinkOperand::Half {
        half,
        amax,
        microkernel,
    }
}
