//! Generic row-store launch finalization and vector-width helpers shared by row-wise map and
//! row-reduce launch preparers.

use cubecl::ir::ElemType;
use cubecl::quant::scheme::{BlockExtent, QuantScheme, QuantStore, QuantValue};
use cubecl::tile::Partitioning;
use cubecl::tile::launch::{CopyEngine, Decline, MoveFill, VectorRequirement, Vectorization};
use cubecl::tile::stage::Pipelining;
use cubek_microkernel::map::{MAX_MAP_STEP_COUNT, MapOperand, MapStep, MapStepOp};
use cubek_microkernel::row_reduce::B;
use cubek_microkernel::row_store::RowStore;
use cubek_std::Hardware;
use cubek_std::microkernel::{CubeStaging, GlobalStream, KernelEstimate};
use cubek_std::operand::TensorId;
use cubek_std::routine::{CubeResources, Grid};
use cubek_std::scope::Scope;
use cubek_std::sink::SinkContract;

use crate::blueprint::CompositionBlueprint;
use crate::planning::{MicrokernelNode, ProblemNode, StagePlan};
use crate::prepare::extract::{StageExtractor, StageSinkCheck};
use crate::prepare::preparer::PreparedStage;
use crate::problem::{ElementaryProblem, MapOp};

const UNSUPPORTED_OUTPUT_SCHEME: &str = "row output quantization scheme is not served by RowStore";

/// Dispatch geometry passed to [`RowStorePreparer::prepare_stage`].
pub struct RowStoreLaunch {
    /// Execution scope hosting the row kernel.
    pub scope: Scope,
    /// Full partitioning before marking runtime-dynamic dimensions.
    pub partitioning: Partitioning,
    /// Cube resource footprint for the launch grid.
    pub resources: CubeResources,
    /// Vector lane count of the row operand.
    pub lane_count: usize,
    /// Total logical output elements.
    pub element_count: usize,
    /// Size in bytes of one output storage element.
    pub out_elem_size_bytes: usize,
    /// Whether the leading batch axis `B` is dynamic.
    pub include_batch: bool,
    /// Output row storage layout.
    pub store: RowStore,
}

/// Shared finalizer and width-settlement helper for row-store stages.
pub struct RowStorePreparer;

impl RowStorePreparer {
    /// Marks the runtime-dynamic dimensions on a row-store kernel partitioning.
    pub fn with_dynamic_dims(
        partitioning: &Partitioning,
        include_batch: bool,
        store: RowStore,
    ) -> Partitioning {
        let store_dims = store.dynamic_dimensions();
        let mut buf = [B; 4];
        let mut len = 0usize;
        if include_batch {
            buf[len] = B;
            len += 1;
        }
        let copy_len = store_dims.len().min(buf.len() - len);
        buf[len..len + copy_len].copy_from_slice(&store_dims[..copy_len]);
        len += copy_len;
        StageExtractor::with_dynamic_dims(partitioning, &buf[..len])
    }

    /// Builds the launch grid, checks `contract`, optionally populates the estimate, and wraps
    /// `node` into a [`PreparedStage`].
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] when `Grid::new` or `contract` validation declines on `hw`.
    pub fn prepare_stage(
        hw: &Hardware,
        stage: &StagePlan,
        contract: Option<&SinkContract>,
        include_estimate: bool,
        launch: RowStoreLaunch,
        node: MicrokernelNode,
        estimate_fn: impl FnOnce(&Grid, &mut KernelEstimate),
    ) -> Result<PreparedStage, Decline> {
        let grid = Grid::new(hw, &launch.partitioning, launch.resources)?;
        let output_shape = StageSinkCheck::row_major(
            launch.scope,
            launch.lane_count,
            launch.element_count,
            launch.out_elem_size_bytes,
            true,
        )
        .validate(hw, &grid, contract)?;
        let estimate = include_estimate.then(|| {
            let mut est = KernelEstimate::from(&grid);
            estimate_fn(&grid, &mut est);
            est
        });
        let kernel_partitioning =
            Self::with_dynamic_dims(&launch.partitioning, launch.include_batch, launch.store);
        let blueprint = CompositionBlueprint::single(launch.scope, kernel_partitioning, node);
        Ok(PreparedStage {
            blueprint,
            grid,
            output_shape,
            workspace_bytes: StageExtractor::new(stage).workspace_bytes(),
            estimate,
        })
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
        if scheme.levels().next().is_none() && scheme.store == QuantStore::Native {
            return Ok(RowStore::Plain);
        }
        if scheme.store == QuantStore::Native
            && matches!(scheme.value, QuantValue::E4M3 | QuantValue::E5M2)
            && scheme.levels().count() == 1
            && matches!(
                scheme.levels().next().map(|l| l.size.extents[0]),
                Some(BlockExtent::WholeAxis)
            )
        {
            return Ok(RowStore::Scaled);
        }
        RowStore::packed(scheme, dim_count).map_err(|_| Decline::Unserved {
            why: UNSUPPORTED_OUTPUT_SCHEME,
        })
    }

    /// Computes the widest vector lane count admitted for a row operand on `hw`.
    pub fn widest_row_lane_count<O: Copy + Eq>(
        hw: &Hardware,
        stage: &StagePlan,
        element: ElemType,
        operand: O,
        requirements: impl IntoIterator<Item = VectorRequirement<O>>,
    ) -> usize {
        let mut vectorization = Vectorization::new();
        for requirement in requirements {
            vectorization.require(requirement);
        }
        StageExtractor::new(stage).apply_binding_alignment(&mut vectorization, operand, element);
        vectorization.width(operand, |_| hw.vector_ceiling(element))
    }

    /// Settles the shared row vector width against `vectorize`, stage bindings, and overhang masks.
    ///
    /// # Assumptions
    ///
    /// - `operands` is non-empty.
    pub fn settle_row_width<O: Copy + Eq>(
        hw: &Hardware,
        stage: &StagePlan,
        element: ElemType,
        store: RowStore,
        partitioning: &Partitioning,
        operands: &[O],
        vectorize: impl FnOnce(&mut Vectorization<O>),
    ) -> usize {
        let primary = operands[0];
        let mut vectorization = Vectorization::new();
        vectorize(&mut vectorization);
        StageExtractor::new(stage).apply_binding_alignment(&mut vectorization, primary, element);
        for &operand in operands {
            if let Some(mask) = store.mask(operand, partitioning) {
                vectorization.require(mask);
            }
        }
        vectorization.width(primary, |_| hw.vector_ceiling(element))
    }

    /// Builds a single-stage direct-global-memory [`CubeStaging`] estimate.
    pub fn single_stage_cube_staging(
        operations: f64,
        reads: Vec<GlobalStream>,
        writes: Vec<GlobalStream>,
    ) -> CubeStaging {
        CubeStaging {
            shared_reads: 0,
            shared_writes: 0,
            operations,
            reads,
            writes,
            stages: 1,
            slot_count: 1,
            pipelining: Pipelining::SINGLE,
            engine: CopyEngine::Units,
            fill: MoveFill::AsStored,
            drain_atomics: 0,
        }
    }

    /// Compiles a pointwise [`ProblemNode`] into one [`MapStep`], resolving input tensor ids with
    /// `resolve`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] with `unsupported_why` if `node` is not a supported pointwise
    /// operation or its input arity mismatches the operation.
    pub fn compile_map_step(
        node: &ProblemNode,
        unsupported_why: &'static str,
        mut resolve: impl FnMut(TensorId) -> Result<MapOperand, Decline>,
    ) -> Result<MapStep, Decline> {
        let ElementaryProblem::Map(op) = node.problem else {
            return Err(Decline::Unserved {
                why: unsupported_why,
            });
        };
        let step_op = map_step_op(op, unsupported_why)?;
        let (lhs, rhs) = match (step_op, node.inputs.as_slice()) {
            (MapStepOp::Zero, []) => (MapOperand::Unused, MapOperand::Unused),
            (MapStepOp::Identity | MapStepOp::Silu | MapStepOp::Exp2, [a]) => {
                (resolve(*a)?, MapOperand::Unused)
            }
            (
                MapStepOp::Add
                | MapStepOp::Sub
                | MapStepOp::Mul
                | MapStepOp::Div
                | MapStepOp::RsqrtEps
                | MapStepOp::ReluMul,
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

    /// Returns the output step index for `operand`, emitting an identity step when `operand`
    /// references an input view directly.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] with `capacity_why` when emitting an identity step exceeds
    /// [`MAX_MAP_STEP_COUNT`], or with `unsupported_why` when `operand` is [`MapOperand::Unused`].
    pub fn ensure_map_output_step(
        steps: &mut [MapStep; MAX_MAP_STEP_COUNT],
        step_count: &mut usize,
        operand: MapOperand,
        capacity_why: &'static str,
        unsupported_why: &'static str,
    ) -> Result<u8, Decline> {
        match operand {
            MapOperand::Step(idx) => Ok(idx),
            MapOperand::Input(input_idx) => Self::push_map_step(
                steps,
                step_count,
                MapStep {
                    op: MapStepOp::Identity,
                    lhs: MapOperand::Input(input_idx),
                    rhs: MapOperand::Unused,
                },
                capacity_why,
            ),
            MapOperand::Unused => Err(Decline::Unserved {
                why: unsupported_why,
            }),
        }
    }
}

fn map_step_op(op: MapOp, unsupported_why: &'static str) -> Result<MapStepOp, Decline> {
    match op {
        MapOp::Identity => Ok(MapStepOp::Identity),
        MapOp::Add => Ok(MapStepOp::Add),
        MapOp::Sub => Ok(MapStepOp::Sub),
        MapOp::Mul => Ok(MapStepOp::Mul),
        MapOp::Div => Ok(MapStepOp::Div),
        MapOp::RsqrtEps => Ok(MapStepOp::RsqrtEps),
        MapOp::Silu => Ok(MapStepOp::Silu),
        MapOp::Exp2 => Ok(MapStepOp::Exp2),
        MapOp::ReluMul => Ok(MapStepOp::ReluMul),
        MapOp::Zero => Ok(MapStepOp::Zero),
        _ => Err(Decline::Unserved {
            why: unsupported_why,
        }),
    }
}
