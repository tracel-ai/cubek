//! Generic row-store launch finalization, map-program assembly, and vector-width helpers shared by
//! row-wise map and row-reduce launch preparers.

use cubecl::ir::ElemType;
use cubecl::quant::scheme::{BlockSize, QuantScheme, QuantStore, QuantValue};
use cubecl::tile::Partitioning;
use cubecl::tile::launch::{CopyEngine, Decline, MoveFill, VectorRequirement, Vectorization};
use cubecl::tile::stage::Pipelining;
use cubek_microkernel::map::{
    MAX_MAP_INPUT_COUNT, MAX_MAP_STEP_COUNT, MapInputView, MapOperand, MapProgram, MapStep,
    MapStepOp,
};
use cubek_microkernel::row_reduce::B;
use cubek_microkernel::row_store::RowStore;
use cubek_std::Hardware;
use cubek_std::microkernel::{CubeStaging, GlobalStream, KernelEstimate};
use cubek_std::operand::TensorId;
use cubek_std::routine::Grid;
use cubek_std::sink::SinkContract;

use crate::planning::{MicrokernelNode, StagePlan};
use crate::prepare::extract::{StageExtractor, StageLaunch};
use crate::prepare::stage::PreparedStage;
use crate::problem::MapOp;

const UNSUPPORTED_OUTPUT_SCHEME: &str = "row output quantization scheme is not served by RowStore";
const NO_SHARED_BYTES: u64 = 0;
const NO_DRAIN_ATOMICS: u64 = 0;

/// Shared finalizer, map-program builder, and width-settlement helper for row-store stages.
pub struct RowStorePreparer;

impl RowStorePreparer {
    /// Builds the launch grid, checks `contract`, optionally populates the estimate, marks
    /// row-store dynamic dimensions, and wraps `node` into a [`PreparedStage`].
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] when `Grid::new` or `contract` validation declines on `hw`.
    #[allow(
        clippy::too_many_arguments,
        reason = "forwards row-store stage parameters to StageExtractor::finalize_stage"
    )]
    pub fn prepare_stage(
        hw: &Hardware,
        stage: &StagePlan,
        contract: Option<&SinkContract>,
        include_estimate: bool,
        launch: StageLaunch,
        include_batch: bool,
        store: RowStore,
        node: MicrokernelNode,
        estimate_fn: impl FnOnce(&Grid, &mut KernelEstimate),
    ) -> Result<PreparedStage, Decline> {
        let store_dims = store.dynamic_dimensions();
        let mut buf = [B; 4];
        let mut len = usize::from(include_batch);
        let copy_len = store_dims.len().min(buf.len() - len);
        buf[len..len + copy_len].copy_from_slice(&store_dims[..copy_len]);
        len += copy_len;
        StageExtractor::new(stage).finalize_stage(
            hw,
            contract,
            include_estimate,
            launch,
            &buf[..len],
            node,
            estimate_fn,
        )
    }

    /// Resolves `scheme` into the [`RowStore`] serving a row of `dim_count` elements.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] when `scheme` is not supported by [`RowStore`].
    pub fn row_store_of_scheme(
        scheme: &QuantScheme,
        dim_count: usize,
    ) -> Result<RowStore, Decline> {
        if let Some(store) = unblocked_row_store(scheme) {
            return Ok(store);
        }
        RowStore::packed(scheme, dim_count).map_err(|_| Decline::Unserved {
            why: UNSUPPORTED_OUTPUT_SCHEME,
        })
    }

    /// Computes the widest vector lane count admitted for a row operand on `hw` across both
    /// `input_element` and `out_element`.
    pub fn widest_row_lane_count<O: Copy + Eq>(
        hw: &Hardware,
        stage: &StagePlan,
        input_element: ElemType,
        out_element: ElemType,
        operand: O,
        requirements: impl IntoIterator<Item = VectorRequirement<O>>,
    ) -> usize {
        let mut vectorization = Vectorization::new();
        for requirement in requirements {
            vectorization.require(requirement);
        }
        StageExtractor::new(stage).apply_binding_alignment(
            &mut vectorization,
            operand,
            input_element,
        );
        let ceiling = hw
            .vector_ceiling(input_element)
            .min(hw.vector_ceiling(out_element));
        vectorization.width(operand, |_| ceiling)
    }

    /// Settles the shared row vector width against `vectorize`, stage bindings, and overhang masks
    /// across both `input_element` and `out_element`.
    #[allow(
        clippy::too_many_arguments,
        reason = "internal width-settlement helper"
    )]
    pub fn settle_row_width<O: Copy + Eq>(
        hw: &Hardware,
        stage: &StagePlan,
        input_element: ElemType,
        out_element: ElemType,
        store: RowStore,
        partitioning: &Partitioning,
        primary: O,
        operands: impl IntoIterator<Item = O>,
        vectorize: impl FnOnce(&mut Vectorization<O>),
    ) -> usize {
        let mut vectorization = Vectorization::new();
        vectorize(&mut vectorization);
        StageExtractor::new(stage).apply_binding_alignment(
            &mut vectorization,
            primary,
            input_element,
        );
        for operand in operands {
            if let Some(mask) = store.mask(operand, partitioning) {
                vectorization.require(mask);
            }
        }
        let ceiling = hw
            .vector_ceiling(input_element)
            .min(hw.vector_ceiling(out_element));
        vectorization.width(primary, |_| ceiling)
    }

    /// Builds a single-stage [`CubeStaging`] estimate with zero shared-memory traffic and zero
    /// drain atomics.
    pub fn cube_staging_plain(
        operations: f64,
        reads: Vec<GlobalStream>,
        writes: Vec<GlobalStream>,
    ) -> CubeStaging {
        Self::cube_staging(operations, reads, writes, NO_SHARED_BYTES, NO_DRAIN_ATOMICS)
    }

    /// Builds a single-stage [`CubeStaging`] estimate with explicit shared-memory traffic and
    /// drain-atomic counts.
    pub fn cube_staging(
        operations: f64,
        reads: Vec<GlobalStream>,
        writes: Vec<GlobalStream>,
        shared_bytes: u64,
        drain_atomics: u64,
    ) -> CubeStaging {
        CubeStaging {
            shared_reads: shared_bytes,
            shared_writes: shared_bytes,
            operations,
            reads,
            writes,
            stages: 1,
            slot_count: 1,
            pipelining: Pipelining::SINGLE,
            engine: CopyEngine::Units,
            fill: MoveFill::AsStored,
            drain_atomics,
        }
    }

    /// Checks that `elem` is a floating-point [`ElemType`], returning [`Decline::Unserved`] with
    /// `why` otherwise.
    pub fn require_float(elem: ElemType, why: &'static str) -> Result<ElemType, Decline> {
        elem.is_float()
            .then_some(elem)
            .ok_or(Decline::Unserved { why })
    }

    /// Looks up a previously compiled [`MapOperand`] for `id` in `values`.
    pub fn lookup_map_operand(
        values: &[(TensorId, MapOperand)],
        id: TensorId,
        why: &'static str,
    ) -> Result<MapOperand, Decline> {
        values
            .iter()
            .find(|&&(tid, _)| tid == id)
            .map(|&(_, operand)| operand)
            .ok_or(Decline::Unserved { why })
    }

    /// Compiles a pointwise [`MapOp`] and its input tensor ids into one [`MapStep`], resolving
    /// operands with `resolve`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] with `unsupported_why` if `op` is unsupported or `inputs`'s
    /// arity mismatches `op`.
    pub fn compile_map_step(
        op: MapOp,
        inputs: &[TensorId],
        unsupported_why: &'static str,
        mut resolve: impl FnMut(TensorId) -> Result<MapOperand, Decline>,
    ) -> Result<MapStep, Decline> {
        let step_op = map_step_op(op, unsupported_why)?;
        let (lhs, rhs) = match (step_op, inputs) {
            (MapStepOp::Zero | MapStepOp::ConstF32(_), []) => {
                (MapOperand::Unused, MapOperand::Unused)
            }
            (
                MapStepOp::Identity
                | MapStepOp::Silu
                | MapStepOp::Exp2
                | MapStepOp::Neg
                | MapStepOp::Abs
                | MapStepOp::Exp
                | MapStepOp::Log
                | MapStepOp::Log2
                | MapStepOp::Sqrt
                | MapStepOp::Rsqrt
                | MapStepOp::Recip
                | MapStepOp::Tanh
                | MapStepOp::Sigmoid,
                [a],
            ) => (resolve(*a)?, MapOperand::Unused),
            (
                MapStepOp::Add
                | MapStepOp::Sub
                | MapStepOp::Mul
                | MapStepOp::Div
                | MapStepOp::RsqrtEps
                | MapStepOp::ReluMul
                | MapStepOp::Min
                | MapStepOp::Max,
                [a, b],
            ) => (resolve(*a)?, resolve(*b)?),
            _ => {
                return Err(Decline::Unserved {
                    why: unsupported_why,
                });
            }
        };
        Ok(MapStep {
            op: step_op,
            lhs,
            rhs,
        })
    }

    /// Appends `step` to `steps` at `*step_count`, returning its step index.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] with `capacity_why` when `*step_count >= MAX_MAP_STEP_COUNT`.
    pub fn push_map_step(
        steps: &mut [MapStep; MAX_MAP_STEP_COUNT],
        step_count: &mut usize,
        step: MapStep,
        capacity_why: &'static str,
    ) -> Result<u8, Decline> {
        if *step_count >= MAX_MAP_STEP_COUNT {
            return Err(Decline::Unserved { why: capacity_why });
        }
        let idx = *step_count as u8;
        steps[*step_count] = step;
        *step_count += 1;
        Ok(idx)
    }

    /// Ensures `target` yields an output step index and assembles the resulting [`MapProgram`].
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] with `capacity_why` when emitting an identity step exceeds
    /// [`MAX_MAP_STEP_COUNT`], or with `unsupported_why` when `target` is [`MapOperand::Unused`].
    #[allow(clippy::too_many_arguments, reason = "internal map-program builder")]
    pub fn finish_map_program(
        input_count: usize,
        inputs: [MapInputView; MAX_MAP_INPUT_COUNT],
        mut steps: [MapStep; MAX_MAP_STEP_COUNT],
        mut step_count: usize,
        target: MapOperand,
        scalar_count: usize,
        capacity_why: &'static str,
        unsupported_why: &'static str,
    ) -> Result<MapProgram, Decline> {
        let output_step_index = match target {
            MapOperand::Step(idx) => idx,
            MapOperand::Input(_) | MapOperand::Scalar(_) => Self::push_map_step(
                &mut steps,
                &mut step_count,
                MapStep {
                    op: MapStepOp::Identity,
                    lhs: target,
                    rhs: MapOperand::Unused,
                },
                capacity_why,
            )?,
            MapOperand::Unused => {
                return Err(Decline::Unserved {
                    why: unsupported_why,
                });
            }
        };
        Ok(MapProgram {
            input_count,
            inputs,
            step_count,
            steps,
            output_step_index,
            scalar_count,
        })
    }
}

fn unblocked_row_store(scheme: &QuantScheme) -> Option<RowStore> {
    let mut levels = scheme.levels();
    let Some(first) = levels.next() else {
        return (scheme.store == QuantStore::Native).then_some(RowStore::Plain);
    };
    let is_per_row_fp8 = levels.next().is_none()
        && matches!(
            (scheme.store, scheme.value),
            (
                QuantStore::Native | QuantStore::PackedU32(0),
                QuantValue::E4M3 | QuantValue::E5M2
            )
        )
        && first.size == BlockSize::ROW;
    is_per_row_fp8.then_some(RowStore::Scaled)
}

fn map_step_op(op: MapOp, unsupported_why: &'static str) -> Result<MapStepOp, Decline> {
    match op {
        MapOp::Identity | MapOp::Cast => Ok(MapStepOp::Identity),
        MapOp::Add => Ok(MapStepOp::Add),
        MapOp::Sub => Ok(MapStepOp::Sub),
        MapOp::Mul => Ok(MapStepOp::Mul),
        MapOp::Div => Ok(MapStepOp::Div),
        MapOp::RsqrtEps => Ok(MapStepOp::RsqrtEps),
        MapOp::Silu => Ok(MapStepOp::Silu),
        MapOp::Exp2 => Ok(MapStepOp::Exp2),
        MapOp::ReluMul => Ok(MapStepOp::ReluMul),
        MapOp::Zero => Ok(MapStepOp::Zero),
        MapOp::Neg => Ok(MapStepOp::Neg),
        MapOp::Abs => Ok(MapStepOp::Abs),
        MapOp::Exp => Ok(MapStepOp::Exp),
        MapOp::Log => Ok(MapStepOp::Log),
        MapOp::Log2 => Ok(MapStepOp::Log2),
        MapOp::Sqrt => Ok(MapStepOp::Sqrt),
        MapOp::Rsqrt => Ok(MapStepOp::Rsqrt),
        MapOp::Recip => Ok(MapStepOp::Recip),
        MapOp::Tanh => Ok(MapStepOp::Tanh),
        MapOp::Sigmoid => Ok(MapStepOp::Sigmoid),
        MapOp::Min => Ok(MapStepOp::Min),
        MapOp::Max => Ok(MapStepOp::Max),
        MapOp::ConstF32(bits) => Ok(MapStepOp::ConstF32(bits)),
        _ => Err(Decline::Unserved {
            why: unsupported_why,
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::RowStorePreparer;
    use cubecl::quant::scheme::{
        BlockScale, BlockSize, QuantScheme, QuantStore, QuantValue, ScaleDtype,
    };
    use cubek_microkernel::row_store::RowStore;

    #[test]
    fn fp8_per_tensor_declines_and_per_row_maps_to_scaled() {
        let per_tensor = QuantScheme::new(QuantValue::E4M3, QuantStore::Native)
            .with_levels([BlockScale::per_tensor(ScaleDtype::F32)]);
        let err = RowStorePreparer::row_store_of_scheme(&per_tensor, 256)
            .expect_err("per-tensor FP8 must not map to per-row RowStore::Scaled");
        assert!(!err.is_broken());

        let per_row = QuantScheme::new(QuantValue::E4M3, QuantStore::Native)
            .with_levels([BlockScale::per_block(BlockSize::ROW, ScaleDtype::F32)]);
        assert_eq!(
            RowStorePreparer::row_store_of_scheme(&per_row, 256),
            Ok(RowStore::Scaled)
        );

        let (_, fp8_per_row) = RowStore::Scaled
            .try_into_quant_scheme()
            .expect("RowStore::Scaled converts to a QuantScheme")
            .expect("RowStore::Scaled is quantified");
        assert_eq!(
            RowStorePreparer::row_store_of_scheme(&fp8_per_row, 256),
            Ok(RowStore::Scaled)
        );
    }
}
