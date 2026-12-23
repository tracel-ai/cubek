//! Shared pure extraction and preparation helpers for standalone reduction composition stages.

use core::num::NonZeroUsize;

use cubecl::ir::{ElemType, FloatKind, IntKind, Type, UIntKind, features::AtomicUsage};
use cubecl::tile::launch::{CopyEngine, Decline, MoveFill, VectorRequirement, Vectorization};
use cubecl::tile::layout::ElemAlignment;
use cubecl::tile::space::{CubeOrder, PlaneOrder, UnitCube};
use cubecl::tile::stage::Pipelining;
use cubecl::tile::{Dimension, Level, Levels, Monoid, Partitioning, Space};
use cubek_microkernel::arrival::HypercubeArrivalGate;
use cubek_microkernel::reduce::cube::{
    CubeStagedReduceMicrokernel, CubeStagedReduceMicrokernelSettings,
};
use cubek_microkernel::reduce::hypercube::{
    HypercubeAtomicReduceMicrokernel, HypercubeLastArrivalReduceMicrokernel,
};
use cubek_microkernel::reduce::plane::{
    PlaneShuffleReduceMicrokernel, PlaneShuffleReduceMicrokernelSettings,
};
use cubek_microkernel::reduce::unit::{
    UnitDirectReduceMicrokernel, UnitDirectReduceMicrokernelSettings,
};
use cubek_microkernel::reduce::{
    BATCH, PARTIALS, REDUCED, ReduceOperand, ReduceOperation, ReduceWorkItem, ReduceWrites, SLOTS,
};
use cubek_microkernel::zero::ZeroOperand;
use cubek_microkernel::zero::unit::{UnitDirectZeroMicrokernel, UnitDirectZeroMicrokernelSettings};
use cubek_std::Hardware;
use cubek_std::algebra::Algebra;
use cubek_std::microkernel::{CubeStaging, GlobalStream, KernelEstimate, Microkernel};
use cubek_std::operand::{OperandBindingSpec, OperandSpec, TensorId};
use cubek_std::routine::{CubeResources, Grid};
use cubek_std::scope::Scope;
use cubek_std::sink::SinkContract;

use crate::blueprint::CompositionBlueprint;
use crate::planning::{MapMicrokernel, MicrokernelNode, ProblemNode, ReduceMicrokernel, StagePlan};
use crate::prepare::extract::{StageExtractor, StageSinkCheck};
use crate::prepare::preparer::PreparedStage;
use crate::problem::{ElementaryProblem, MapOp};
use crate::settings::{
    CubeCompositionSettings, HypercubeCompositionSettings, HypercubeReduceMode,
    PlaneCompositionSettings, UnitCompositionSettings,
};

const UNSUPPORTED_REDUCE: &str = "stage does not match a standalone single-axis reduction";
const UNSUPPORTED_ZERO: &str = "stage does not match a standalone zero-fill map";
const UNSUPPORTED_ALGEBRA: &str = "reduction algebra is not served by the reduce microkernels";
const UNSUPPORTED_INDICES: &str =
    "two-output reduction with indices is supported only for Max, Min, ArgMax, ArgMin, and TopK";
const INVALID_RUNTIME_K: &str = "top-k runtime_k_input must reference a scalar integer operand";
const EMPTY_TOP_K: &str = "top-k reduction requires a slot extent of at least one";
const EMPTY_REDUCE_EXTENT: &str = "reduction requires a non-empty reduced dimension";
const ZERO_UNITS: &str = "unit reduction requires at least one unit per cube";
const ZERO_PLANES: &str = "plane reduction requires at least one plane per cube";
const ZERO_SPLIT_COUNT: &str = "hypercube reduction split_count must be at least one";
const NO_ATOMIC_ADD: &str = "the device has no atomic add for the output's element";
const ROW_PAST_32_BITS: &str = "a row split across cubes holds more values than 32 bits count";
const UNBOUND_LINES_NARROWER: &str =
    "the microkernel reads narrower lines than the caller's input is stated at";
const DEFAULT_UNIT_LINES: usize = 32;

/// Extracted dimensions, operation, and element metadata of a standalone reduction stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReduceSpecs {
    /// Number of independent rows reduced.
    pub row_count: usize,
    /// Number of elements along the reduced dimension.
    pub reduced_count: usize,
    /// Number of output cells written per row (`1` or `k` for top-k).
    pub written_per_row_count: usize,
    /// Extent of the input's innermost dimension along which vector lines stay.
    pub line_extent: usize,
    /// Reduction operation executed by the microkernel.
    pub operation: ReduceOperation,
    /// Whether values, indices, or both are written.
    pub writes: ReduceWrites,
    /// Identifier of the primary input operand.
    pub input_id: TensorId,
    /// Identifier of the primary output operand.
    pub out_id: TensorId,
    /// Identifier of the secondary indices output operand, when present.
    pub indices_id: Option<TensorId>,
    /// Input storage element type.
    pub input_elem: ElemType,
    /// Accumulator element type.
    pub accum_elem: ElemType,
    /// Primary output element type.
    pub out_elem: ElemType,
    /// Secondary indices output element type when [`writes`](Self::writes) is [`ReduceWrites::Both`].
    pub indices_elem: Option<ElemType>,
    /// Whether the reduced dimension is innermost (contiguous) in the input tensor.
    pub reduced_is_innermost: bool,
    /// Whether the stage carries a validated runtime `k` scalar input.
    pub has_runtime_k: bool,
}

impl ReduceSpecs {
    /// Builds the canonical [`ReduceWorkItem`] for this stage.
    pub fn work_item(&self) -> ReduceWorkItem {
        ReduceWorkItem {
            operation: self.operation,
            input: self.input_elem,
            accumulator: self.accum_elem,
            lines_along: match self.reduced_is_innermost {
                true => REDUCED,
                false => BATCH,
            },
            writes: self.writes,
        }
    }

    /// Returns the total number of elements written to the primary output.
    pub fn output_element_count(&self) -> usize {
        self.row_count.saturating_mul(self.written_per_row_count)
    }

    /// Returns the canonical reduction [`Space`] over `BATCH`, `REDUCED`, and `SLOTS`.
    pub fn space(&self) -> Space {
        Space::new(&[
            (BATCH, self.row_count),
            (REDUCED, self.reduced_count),
            (SLOTS, self.written_per_row_count),
        ])
    }

    /// Returns the number of batch rows covered by one owner box at `lane_count`.
    fn box_rows(&self, lane_count: usize) -> usize {
        match self.reduced_is_innermost {
            true => 1,
            false => lane_count,
        }
    }

    /// Returns the owner box for a single line of rows at `lane_count`.
    pub fn owner_box(&self, lane_count: usize) -> [(Dimension, usize); 2] {
        [
            (BATCH, self.box_rows(lane_count)),
            (SLOTS, self.written_per_row_count),
        ]
    }

    /// Structurally extracts a standalone single-axis reduction (or mean) specification from
    /// `stage`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] if `stage` is neither a single [`ElementaryProblem::Reduce`]
    /// node with a supported [`Algebra`] nor a `Reduce(Monoid::Sum)` followed by scalar `Map(Div)`, or if
    /// its output arity or optional `runtime_k_input` scalar operand is unsupported.
    pub fn extract(stage: &StagePlan) -> Result<Self, Decline> {
        let extractor = StageExtractor::new(stage);
        if let Some(mean) = match_mean_nodes(stage, extractor) {
            return extract_mean(stage, extractor, mean);
        }
        let node = extractor.single_node(UNSUPPORTED_REDUCE)?;
        extract_single_reduce(stage, extractor, node)
    }

    /// Returns whether `stage` is a standalone reduction node or a fused `Reduce(Monoid::Sum)` + scalar
    /// `Map(Div)` mean pair.
    pub fn is_standalone(stage: &StagePlan) -> bool {
        let is_single = matches!(
            stage.problem.nodes(),
            [node] if matches!(node.problem, ElementaryProblem::Reduce { .. })
        );
        is_single || match_mean_nodes(stage, StageExtractor::new(stage)).is_some()
    }

    /// Returns whether `stage` is a standalone single-output [`MapOp::Zero`] fill node.
    pub fn is_zero(stage: &StagePlan) -> bool {
        matches!(
            stage.problem.nodes(),
            [node]
                if node.problem == ElementaryProblem::Map(MapOp::Zero)
                    && node.inputs.is_empty()
                    && node.outputs.len() == 1
        )
    }
}

struct MeanNodes {
    reduce_dim: Dimension,
    input_id: TensorId,
    mid_id: TensorId,
    count_id: TensorId,
    out_id: TensorId,
}

fn match_mean_nodes(stage: &StagePlan, extractor: StageExtractor<'_>) -> Option<MeanNodes> {
    let [reduce, div] = stage.problem.nodes() else {
        return None;
    };
    let ElementaryProblem::Reduce {
        algebra: Algebra::Monoid(Monoid::Sum),
        dims,
        runtime_k_input: None,
    } = &reduce.problem
    else {
        return None;
    };
    let [reduce_dim] = dims.as_slice() else {
        return None;
    };
    let [input_id] = reduce.inputs.as_slice() else {
        return None;
    };
    let [mid_id] = reduce.outputs.as_slice() else {
        return None;
    };
    if div.problem != ElementaryProblem::Map(MapOp::Div) {
        return None;
    }
    let [div_lhs, count_id] = div.inputs.as_slice() else {
        return None;
    };
    let [out_id] = div.outputs.as_slice() else {
        return None;
    };
    if div_lhs != mid_id
        || !extractor
            .operand(*count_id, UNSUPPORTED_REDUCE)
            .ok()?
            .is_scalar
    {
        return None;
    }
    Some(MeanNodes {
        reduce_dim: *reduce_dim,
        input_id: *input_id,
        mid_id: *mid_id,
        count_id: *count_id,
        out_id: *out_id,
    })
}

fn extract_mean(
    stage: &StagePlan,
    extractor: StageExtractor<'_>,
    mean: MeanNodes,
) -> Result<ReduceSpecs, Decline> {
    let input = extractor.operand(mean.input_id, UNSUPPORTED_REDUCE)?;
    let _mid = extractor.operand(mean.mid_id, UNSUPPORTED_REDUCE)?;
    let _out = extractor.operand(mean.out_id, UNSUPPORTED_REDUCE)?;
    let input_binding = extractor.binding(mean.input_id).ok_or(Decline::Unserved {
        why: UNSUPPORTED_REDUCE,
    })?;
    let out_binding = extractor.binding(mean.out_id).ok_or(Decline::Unserved {
        why: UNSUPPORTED_REDUCE,
    })?;
    let accum_elem = out_binding
        .accumulator_elem
        .or_else(|| {
            extractor
                .binding(mean.mid_id)
                .or_else(|| extractor.binding(mean.count_id))
                .map(|binding| binding.storage_elem)
        })
        .unwrap_or_else(|| accumulator_for(ReduceOperation::Mean, input_binding.storage_elem));
    let space = stage.problem.space();
    let reduced_count = space.extent(mean.reduce_dim);
    if reduced_count == 0 {
        return Err(Decline::Unserved {
            why: EMPTY_REDUCE_EXTENT,
        });
    }
    Ok(ReduceSpecs {
        row_count: count_rows(space, &input.dims, mean.reduce_dim),
        reduced_count,
        written_per_row_count: 1,
        line_extent: input.dims.last().map_or(1, |&d| space.extent(d)),
        operation: ReduceOperation::Mean,
        writes: ReduceWrites::Values,
        input_id: mean.input_id,
        out_id: mean.out_id,
        indices_id: None,
        input_elem: input_binding.storage_elem,
        accum_elem,
        out_elem: out_binding.storage_elem,
        indices_elem: None,
        reduced_is_innermost: input.dims.last().copied() == Some(mean.reduce_dim),
        has_runtime_k: false,
    })
}

fn extract_single_reduce(
    stage: &StagePlan,
    extractor: StageExtractor<'_>,
    node: &ProblemNode,
) -> Result<ReduceSpecs, Decline> {
    let ElementaryProblem::Reduce {
        algebra,
        dims,
        runtime_k_input,
    } = &node.problem
    else {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_REDUCE,
        });
    };
    let [reduce_dim] = dims.as_slice() else {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_REDUCE,
        });
    };
    let Some(&input_id) = node.inputs.first() else {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_REDUCE,
        });
    };
    let input = extractor.operand(input_id, UNSUPPORTED_REDUCE)?;
    let input_binding = extractor.binding(input_id).ok_or(Decline::Unserved {
        why: UNSUPPORTED_REDUCE,
    })?;
    let has_runtime_k = validate_runtime_k(extractor, *runtime_k_input)?;
    let (out_id, out, out_elem, accum_override, indices_id, indices_elem) =
        match node.outputs.as_slice() {
            [out_id] => extract_single_output(extractor, *out_id)?,
            [val_id, idx_id] => extract_indexed_outputs(extractor, *val_id, *idx_id)?,
            _ => {
                return Err(Decline::Unserved {
                    why: UNSUPPORTED_REDUCE,
                });
            }
        };
    let space = stage.problem.space();
    let reduced_count = space.extent(*reduce_dim);
    if reduced_count == 0 {
        return Err(Decline::Unserved {
            why: EMPTY_REDUCE_EXTENT,
        });
    }
    let (operation, writes) = map_algebra(
        *algebra,
        indices_elem.is_some(),
        space,
        &input.dims,
        out,
        *reduce_dim,
    )?;
    Ok(ReduceSpecs {
        row_count: count_rows(space, &input.dims, *reduce_dim),
        reduced_count,
        written_per_row_count: operation.written_per_row(),
        line_extent: input.dims.last().map_or(1, |&d| space.extent(d)),
        operation,
        writes,
        input_id,
        out_id,
        indices_id,
        input_elem: input_binding.storage_elem,
        accum_elem: accum_override
            .unwrap_or_else(|| accumulator_for(operation, input_binding.storage_elem)),
        out_elem,
        indices_elem,
        reduced_is_innermost: input.dims.last().copied() == Some(*reduce_dim),
        has_runtime_k,
    })
}

type ExtractedOutputs<'a> = (
    TensorId,
    &'a cubek_std::operand::OperandSpec,
    ElemType,
    Option<ElemType>,
    Option<TensorId>,
    Option<ElemType>,
);

fn extract_single_output<'a>(
    extractor: StageExtractor<'a>,
    out_id: TensorId,
) -> Result<ExtractedOutputs<'a>, Decline> {
    let out = extractor.operand(out_id, UNSUPPORTED_REDUCE)?;
    let out_binding = extractor.binding(out_id).ok_or(Decline::Unserved {
        why: UNSUPPORTED_REDUCE,
    })?;
    Ok((
        out_id,
        out,
        out_binding.storage_elem,
        out_binding.accumulator_elem,
        None,
        None,
    ))
}

fn extract_indexed_outputs<'a>(
    extractor: StageExtractor<'a>,
    val_id: TensorId,
    idx_id: TensorId,
) -> Result<ExtractedOutputs<'a>, Decline> {
    let val = extractor.operand(val_id, UNSUPPORTED_REDUCE)?;
    let _idx = extractor.operand(idx_id, UNSUPPORTED_REDUCE)?;
    let val_binding = extractor.binding(val_id).ok_or(Decline::Unserved {
        why: UNSUPPORTED_REDUCE,
    })?;
    let idx_binding = extractor.binding(idx_id).ok_or(Decline::Unserved {
        why: UNSUPPORTED_REDUCE,
    })?;
    Ok((
        val_id,
        val,
        val_binding.storage_elem,
        val_binding.accumulator_elem,
        Some(idx_id),
        Some(idx_binding.storage_elem),
    ))
}

fn validate_runtime_k(
    extractor: StageExtractor<'_>,
    runtime_k_input: Option<TensorId>,
) -> Result<bool, Decline> {
    let Some(k_id) = runtime_k_input else {
        return Ok(false);
    };
    let k_spec = extractor.operand(k_id, UNSUPPORTED_REDUCE)?;
    let k_binding = extractor.binding(k_id).ok_or(Decline::Unserved {
        why: INVALID_RUNTIME_K,
    })?;
    let is_int = matches!(
        k_binding.storage_elem,
        ElemType::UInt(_) | ElemType::Int(_) | ElemType::Index
    );
    if !k_spec.is_scalar || !is_int {
        return Err(Decline::Unserved {
            why: INVALID_RUNTIME_K,
        });
    }
    Ok(true)
}

fn count_rows(space: &Space, input_dims: &[Dimension], reduce_dim: Dimension) -> usize {
    input_dims
        .iter()
        .filter(|&&d| d != reduce_dim)
        .fold(1usize, |acc, &d| acc.saturating_mul(space.extent(d)))
}

/// Pure launch preparer for standalone single-axis reduction stages across all four scopes.
pub struct ReducePreparer;

impl ReducePreparer {
    /// Prepares a unit-scope standalone reduction stage.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] when settings, operand extraction, or the sink contract are
    /// declined on `hw`.
    pub fn prepare_unit(
        hw: &Hardware,
        stage: &StagePlan,
        settings: &UnitCompositionSettings,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        if settings.units_per_cube_count == 0 {
            return Err(Decline::Unserved { why: ZERO_UNITS });
        }
        let specs = ReduceSpecs::extract(stage)?;
        let item = specs.work_item();
        let microkernel =
            UnitDirectReduceMicrokernel::best(hw, &item, &UnitDirectReduceMicrokernelSettings)?;
        let lane_count = resolve_lane_count(hw, &specs, stage, &microkernel, [None, None])?;
        let (plane_width, unit_cube) = clamped_unit_cube(hw, settings.units_per_cube_count);
        let levels = Levels::leaf(&specs.owner_box(lane_count))
            .launch_units(&[BATCH], unit_cube)
            .build();
        let box_rows = specs.box_rows(lane_count);
        let row_boxes = specs.row_count.div_ceil(box_rows);
        finalize_reduce(
            hw,
            stage,
            contract,
            include_estimate,
            ReduceLaunch {
                scope: Scope::Unit,
                partitioning: Partitioning::new(specs.space(), levels),
                resources: CubeResources {
                    plane_width,
                    shared_memory: 0,
                },
                lane_count,
                output_element_count: specs.output_element_count(),
                out_elem_size_bytes: specs.out_elem.size().max(1),
                extra_workspace_bytes: 0,
            },
            MicrokernelNode::Reduce(ReduceMicrokernel::UnitDirect(microkernel)),
            |grid, estimate| {
                microkernel.estimate(&item, &(), grid.planes(), estimate);
                let cube_boxes = (grid.launch.units_per_cube() as usize)
                    .min(row_boxes)
                    .max(1);
                let cube_rows = (cube_boxes * box_rows).min(specs.row_count).max(1);
                estimate.staging = Some(whole_row_staging(&specs, cube_rows, lane_count, 0));
            },
        )
    }

    /// Prepares a unit-scope standalone zero-fill stage for a reduction output.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] when settings, operand extraction, or the sink contract are
    /// declined on `hw`.
    pub fn prepare_unit_zero(
        hw: &Hardware,
        stage: &StagePlan,
        settings: &UnitCompositionSettings,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        if settings.units_per_cube_count == 0 {
            return Err(Decline::Unserved { why: ZERO_UNITS });
        }
        let specs = ZeroSpecs::extract(stage)?;
        let microkernel =
            UnitDirectZeroMicrokernel::best(hw, &(), &UnitDirectZeroMicrokernelSettings)?;
        let lane_count = resolve_zero_lane_count(hw, &specs, stage, &microkernel);
        let box_rows = match specs.batch_is_innermost {
            true => lane_count,
            false => 1,
        };
        let row_boxes = specs.row_count.div_ceil(box_rows);
        let (plane_width, unit_cube) = clamped_unit_cube(hw, settings.units_per_cube_count);
        let levels = Levels::leaf(&[(BATCH, box_rows), (SLOTS, specs.written_per_row_count)])
            .launch_units(&[BATCH], unit_cube)
            .build();
        let space = Space::new(&[
            (BATCH, specs.row_count),
            (REDUCED, specs.reduced_count),
            (SLOTS, specs.written_per_row_count),
        ]);
        finalize_reduce(
            hw,
            stage,
            contract,
            include_estimate,
            ReduceLaunch {
                scope: Scope::Unit,
                partitioning: Partitioning::new(space, levels),
                resources: CubeResources {
                    plane_width,
                    shared_memory: 0,
                },
                lane_count,
                output_element_count: specs.row_count.saturating_mul(specs.written_per_row_count),
                out_elem_size_bytes: specs.out_elem.size().max(1),
                extra_workspace_bytes: 0,
            },
            MicrokernelNode::Map(MapMicrokernel::UnitZero(microkernel)),
            |grid, estimate| {
                microkernel.estimate(&(), &(), grid.planes(), estimate);
                let cube_boxes = (grid.launch.units_per_cube() as usize)
                    .min(row_boxes)
                    .max(1);
                let cube_rows = (cube_boxes * box_rows).min(specs.row_count).max(1);
                estimate.staging = Some(zero_staging(&specs, cube_rows, lane_count));
            },
        )
    }

    /// Prepares a plane-scope standalone reduction stage.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] when settings, plane features, or the sink contract are
    /// declined on `hw`.
    pub fn prepare_plane(
        hw: &Hardware,
        stage: &StagePlan,
        settings: &PlaneCompositionSettings,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        if settings.planes_per_cube_count == 0 {
            return Err(Decline::Unserved { why: ZERO_PLANES });
        }
        let specs = ReduceSpecs::extract(stage)?;
        let item = specs.work_item();
        let microkernel =
            PlaneShuffleReduceMicrokernel::best(hw, &item, &PlaneShuffleReduceMicrokernelSettings)?;
        let lane_count = resolve_lane_count(hw, &specs, stage, &microkernel, [None, None])?;
        let microkernel = microkernel.across_rows(hw, lane_count, specs.row_count);
        let levels = microkernel
            .levels(&specs.owner_box(lane_count))
            .launch_planes(
                &[BATCH],
                PlaneOrder::new(
                    &[(BATCH, settings.planes_per_cube_count as usize)],
                    CubeOrder::RowMajor,
                ),
            )
            .build();
        let box_rows = specs.box_rows(lane_count);
        let row_boxes = specs.row_count.div_ceil(box_rows);
        finalize_reduce(
            hw,
            stage,
            contract,
            include_estimate,
            ReduceLaunch {
                scope: Scope::Plane,
                partitioning: Partitioning::new(specs.space(), levels),
                resources: CubeResources {
                    plane_width: microkernel.lanes() as u32,
                    shared_memory: 0,
                },
                lane_count,
                output_element_count: specs.output_element_count(),
                out_elem_size_bytes: specs.out_elem.size().max(1),
                extra_workspace_bytes: 0,
            },
            MicrokernelNode::Reduce(ReduceMicrokernel::PlaneShuffle(microkernel)),
            |grid, estimate| {
                let planes = grid.planes();
                microkernel.estimate(&item, &(), planes, estimate);
                let cube_boxes = (planes.count * microkernel.lines_across())
                    .min(row_boxes)
                    .max(1);
                let cube_rows = (cube_boxes * box_rows).min(specs.row_count).max(1);
                let run_elements = (microkernel.lanes() * lane_count).min(specs.line_extent.max(1));
                estimate.staging = Some(whole_row_staging(&specs, cube_rows, run_elements, 0));
            },
        )
    }

    /// Prepares a cube-scope standalone reduction stage.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] when settings, plane features, shared memory, or the sink
    /// contract are declined on `hw`.
    pub fn prepare_cube(
        hw: &Hardware,
        stage: &StagePlan,
        settings: &CubeCompositionSettings,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        if settings.planes_per_cube_count == 0 {
            return Err(Decline::Unserved { why: ZERO_PLANES });
        }
        let specs = ReduceSpecs::extract(stage)?;
        let item = specs.work_item();
        let mk_settings = CubeStagedReduceMicrokernelSettings {
            plane_count: settings.planes_per_cube_count as usize,
        };
        let microkernel = CubeStagedReduceMicrokernel::best(hw, &item, &mk_settings)?;
        let lane_count = resolve_lane_count(hw, &specs, stage, &microkernel, [None, None])?;
        let microkernel = microkernel.across_rows(hw, lane_count, specs.row_count);
        let levels = microkernel
            .levels(&specs.owner_box(lane_count))
            .cubes(&[BATCH])
            .build();
        let shared_memory = microkernel.shared_memory_bytes_at_lane_count(lane_count);
        let box_rows = specs.box_rows(lane_count);
        let row_boxes = specs.row_count.div_ceil(box_rows);
        finalize_reduce(
            hw,
            stage,
            contract,
            include_estimate,
            ReduceLaunch {
                scope: Scope::Cube,
                partitioning: Partitioning::new(specs.space(), levels),
                resources: CubeResources {
                    plane_width: microkernel.launch_plane_width() as u32,
                    shared_memory,
                },
                lane_count,
                output_element_count: specs.output_element_count(),
                out_elem_size_bytes: specs.out_elem.size().max(1),
                extra_workspace_bytes: 0,
            },
            MicrokernelNode::Reduce(ReduceMicrokernel::CubeStaged(microkernel)),
            |grid, estimate| {
                let planes = grid.planes();
                microkernel.estimate(&item, &(), planes, estimate);
                let cube_boxes = microkernel.lines_across().min(row_boxes).max(1);
                let cube_rows = (cube_boxes * box_rows).min(specs.row_count).max(1);
                let run_elements = (planes.width * lane_count).min(specs.line_extent.max(1));
                estimate.staging = Some(whole_row_staging(
                    &specs,
                    cube_rows,
                    run_elements,
                    shared_memory as u64,
                ));
            },
        )
    }

    /// Prepares a hypercube-scope standalone reduction stage using last-arrival merge or direct
    /// atomic add according to [`HypercubeCompositionSettings::reduce_mode`].
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] when `hw` lacks cube-meeting support (or required atomics),
    /// settings are invalid, or the sink contract is violated.
    pub fn prepare_hypercube(
        hw: &Hardware,
        stage: &StagePlan,
        settings: &HypercubeCompositionSettings,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        if settings.split_count == 0 {
            return Err(Decline::Unserved {
                why: ZERO_SPLIT_COUNT,
            });
        }
        if settings.cube.planes_per_cube_count == 0 {
            return Err(Decline::Unserved { why: ZERO_PLANES });
        }
        let specs = ReduceSpecs::extract(stage)?;
        let item = specs.work_item();
        let mk_settings = CubeStagedReduceMicrokernelSettings {
            plane_count: settings.cube.planes_per_cube_count as usize,
        };
        let unit_lines = settings
            .cube
            .lines_per_unit_count
            .map_or(DEFAULT_UNIT_LINES, NonZeroUsize::get);
        let use_atomic = match settings.reduce_mode {
            HypercubeReduceMode::Atomic => true,
            HypercubeReduceMode::LastArrival => false,
            HypercubeReduceMode::Auto => {
                specs.operation == ReduceOperation::Sum
                    && specs.writes == ReduceWrites::Values
                    && HypercubeArrivalGate::runs_on(hw).is_err()
            }
        };
        match use_atomic {
            true => prepare_hypercube_atomic_reduce(
                hw,
                stage,
                &specs,
                &item,
                &mk_settings,
                unit_lines,
                contract,
                include_estimate,
            ),
            false => prepare_hypercube_last_arrival_reduce(
                hw,
                stage,
                &specs,
                &item,
                &mk_settings,
                unit_lines,
                contract,
                include_estimate,
            ),
        }
    }
}

struct ZeroSpecs {
    out_id: TensorId,
    out_elem: ElemType,
    row_count: usize,
    reduced_count: usize,
    written_per_row_count: usize,
    batch_is_innermost: bool,
    line_extent: usize,
}

impl ZeroSpecs {
    fn extract(stage: &StagePlan) -> Result<Self, Decline> {
        let extractor = StageExtractor::new(stage);
        let node = extractor.single_node(UNSUPPORTED_ZERO)?;
        if node.problem != ElementaryProblem::Map(MapOp::Zero) || !node.inputs.is_empty() {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_ZERO,
            });
        }
        let [out_id] = node.outputs.as_slice() else {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_ZERO,
            });
        };
        let out = extractor.operand(*out_id, UNSUPPORTED_ZERO)?;
        let out_binding = extractor.binding(*out_id).ok_or(Decline::Unserved {
            why: UNSUPPORTED_ZERO,
        })?;
        let space = stage.problem.space();
        let written_per_row_count = match out.dims.contains(&SLOTS) {
            true => space.extent(SLOTS),
            false => 1,
        };
        let reduced_count = match space.contains(REDUCED) {
            true => space.extent(REDUCED),
            false => 1,
        };
        let row_count = count_rows(space, &out.dims, SLOTS);
        let batch_is_innermost = out.dims.last().is_some_and(|&d| d != SLOTS);
        let line_extent = match batch_is_innermost {
            true => out.dims.last().map_or(1, |&d| space.extent(d)),
            false => 1,
        };
        Ok(Self {
            out_id: *out_id,
            out_elem: out_binding.storage_elem,
            row_count,
            reduced_count,
            written_per_row_count,
            batch_is_innermost,
            line_extent,
        })
    }
}

struct ReduceLaunch {
    scope: Scope,
    partitioning: Partitioning,
    resources: CubeResources,
    lane_count: usize,
    output_element_count: usize,
    out_elem_size_bytes: usize,
    extra_workspace_bytes: usize,
}

struct HypercubeSplitLayout {
    row_lanes: usize,
    part: usize,
    box_rows: usize,
    levels: Vec<Level>,
}

fn clamped_unit_cube(hw: &Hardware, target_units: u32) -> (u32, UnitCube) {
    let limits = &hw.properties.hardware;
    let dispatch_plane = hw
        .dispatch_plane_size()
        .min(limits.max_units_per_cube)
        .min(limits.max_cube_dim.0)
        .max(1);
    let plane_width = target_units.min(dispatch_plane).max(1);
    let plane_count = (target_units / plane_width).max(1) as usize;
    (
        plane_width,
        UnitCube {
            plane_unit_count: plane_width as usize,
            plane_count,
        },
    )
}

fn hypercube_split_layout(
    specs: &ReduceSpecs,
    item: &ReduceWorkItem,
    lane_count: usize,
    part_units: usize,
    unit_lines: usize,
) -> HypercubeSplitLayout {
    let row_lanes = item.row_lanes_at_lane_count(lane_count).max(1);
    let part = part_units
        .saturating_mul(unit_lines)
        .saturating_mul(row_lanes)
        .max(1);
    let box_rows = specs.box_rows(lane_count);
    let levels = Levels::leaf(&[
        (BATCH, box_rows),
        (REDUCED, part),
        (SLOTS, specs.written_per_row_count),
    ])
    .cubes(&[REDUCED, BATCH])
    .build();
    HypercubeSplitLayout {
        row_lanes,
        part,
        box_rows,
        levels,
    }
}

fn finalize_reduce(
    hw: &Hardware,
    stage: &StagePlan,
    contract: Option<&SinkContract>,
    include_estimate: bool,
    launch: ReduceLaunch,
    node: MicrokernelNode,
    estimate_fn: impl FnOnce(&Grid, &mut KernelEstimate),
) -> Result<PreparedStage, Decline> {
    let grid = Grid::new(hw, &launch.partitioning, launch.resources)?;
    let output_shape = StageSinkCheck::row_major(
        launch.scope,
        launch.lane_count,
        launch.output_element_count,
        launch.out_elem_size_bytes,
        false,
    )
    .validate(hw, &grid, contract)?;
    let estimate = include_estimate.then(|| {
        let mut est = KernelEstimate::from(&grid);
        estimate_fn(&grid, &mut est);
        est
    });
    let blueprint = CompositionBlueprint::single(
        launch.scope,
        dynamic_reduce_partitioning(&launch.partitioning),
        node,
    );
    Ok(PreparedStage {
        blueprint,
        grid,
        output_shape,
        workspace_bytes: StageExtractor::new(stage)
            .workspace_bytes()
            .saturating_add(launch.extra_workspace_bytes),
        estimate,
    })
}

#[allow(clippy::too_many_arguments, reason = "internal preparation helper")]
fn prepare_hypercube_last_arrival_reduce(
    hw: &Hardware,
    stage: &StagePlan,
    specs: &ReduceSpecs,
    item: &ReduceWorkItem,
    mk_settings: &CubeStagedReduceMicrokernelSettings,
    unit_lines: usize,
    contract: Option<&SinkContract>,
    include_estimate: bool,
) -> Result<PreparedStage, Decline> {
    if u32::try_from(specs.reduced_count).is_err() {
        return Err(Decline::Unserved {
            why: ROW_PAST_32_BITS,
        });
    }
    HypercubeArrivalGate::runs_on(hw)?;
    let microkernel = HypercubeLastArrivalReduceMicrokernel::best(hw, item, mk_settings)?;
    let carries_indices = specs.operation.carrier().carries_indices();
    let extra_elements = [
        Some(specs.accum_elem),
        carries_indices.then_some(ElemType::UInt(UIntKind::U32)),
    ];
    let lane_count = resolve_lane_count(hw, specs, stage, &microkernel, extra_elements)?;
    let split = hypercube_split_layout(
        specs,
        item,
        lane_count,
        microkernel.part().units(),
        unit_lines,
    );
    let part_count = specs.reduced_count.div_ceil(split.part).max(1);
    let partial_count = part_count
        .saturating_mul(specs.written_per_row_count)
        .saturating_mul(split.row_lanes);
    let space = Space::new(&[
        (BATCH, specs.row_count),
        (REDUCED, specs.reduced_count),
        (SLOTS, specs.written_per_row_count),
        (PARTIALS, partial_count),
    ]);
    let row_boxes = specs.row_count.div_ceil(split.box_rows);
    let partials_bytes = row_boxes
        .saturating_mul(partial_count)
        .saturating_mul(specs.accum_elem.size().max(1));
    let partial_indices_bytes = match carries_indices {
        true => row_boxes
            .saturating_mul(partial_count)
            .saturating_mul(size_of::<u32>()),
        false => 0,
    };
    let shared_memory = microkernel.shared_memory_bytes_at_lane_count(lane_count);
    finalize_reduce(
        hw,
        stage,
        contract,
        include_estimate,
        ReduceLaunch {
            scope: Scope::Hypercube,
            partitioning: Partitioning::new(space, split.levels),
            resources: CubeResources {
                plane_width: microkernel.part().units() as u32,
                shared_memory,
            },
            lane_count,
            output_element_count: specs.output_element_count(),
            out_elem_size_bytes: specs.out_elem.size().max(1),
            extra_workspace_bytes: partials_bytes.saturating_add(partial_indices_bytes),
        },
        MicrokernelNode::Reduce(ReduceMicrokernel::HypercubeLastArrival(microkernel)),
        |grid, estimate| {
            let planes = grid.planes();
            microkernel.estimate(item, &(), planes, estimate);
            estimate.staging = Some(last_arrival_staging(
                specs,
                split.box_rows,
                split.part,
                split.row_lanes,
                lane_count,
                planes.width,
                shared_memory as u64,
            ));
        },
    )
}

#[allow(clippy::too_many_arguments, reason = "internal preparation helper")]
fn prepare_hypercube_atomic_reduce(
    hw: &Hardware,
    stage: &StagePlan,
    specs: &ReduceSpecs,
    item: &ReduceWorkItem,
    mk_settings: &CubeStagedReduceMicrokernelSettings,
    unit_lines: usize,
    contract: Option<&SinkContract>,
    include_estimate: bool,
) -> Result<PreparedStage, Decline> {
    HypercubeAtomicReduceMicrokernel::admits(item)?;
    if !hw
        .properties
        .atomic_type_usage(Type::atomic(specs.out_elem))
        .contains(AtomicUsage::Add)
    {
        return Err(Decline::Unserved { why: NO_ATOMIC_ADD });
    }
    let microkernel = HypercubeAtomicReduceMicrokernel::best(hw, item, mk_settings)?;
    let lane_count = resolve_lane_count(hw, specs, stage, &microkernel, [None, None])?;
    let split = hypercube_split_layout(
        specs,
        item,
        lane_count,
        microkernel.part().units(),
        unit_lines,
    );
    let shared_memory = microkernel
        .part()
        .shared_memory_bytes_at_lane_count(lane_count);
    finalize_reduce(
        hw,
        stage,
        contract,
        include_estimate,
        ReduceLaunch {
            scope: Scope::Hypercube,
            partitioning: Partitioning::new(specs.space(), split.levels),
            resources: CubeResources {
                plane_width: microkernel.part().units() as u32,
                shared_memory,
            },
            lane_count,
            output_element_count: specs.output_element_count(),
            out_elem_size_bytes: specs.out_elem.size().max(1),
            extra_workspace_bytes: 0,
        },
        MicrokernelNode::Reduce(ReduceMicrokernel::HypercubeAtomic(microkernel)),
        |grid, estimate| {
            let planes = grid.planes();
            microkernel.estimate(item, &(), planes, estimate);
            estimate.staging = Some(atomic_staging(
                specs,
                split.box_rows,
                split.part,
                lane_count,
                planes.width,
                shared_memory as u64,
            ));
        },
    )
}

fn reduce_staging(
    operations: f64,
    reads: Vec<GlobalStream>,
    writes: Vec<GlobalStream>,
    shared_bytes: u64,
    drain_atomics: u64,
) -> CubeStaging {
    CubeStaging {
        operations,
        reads,
        writes,
        stages: 1,
        slot_count: 1,
        drain_atomics,
        shared_reads: shared_bytes,
        shared_writes: shared_bytes,
        pipelining: Pipelining::SINGLE,
        engine: CopyEngine::Units,
        fill: MoveFill::AsStored,
    }
}

fn whole_row_staging(
    specs: &ReduceSpecs,
    cube_rows: usize,
    run_elements: usize,
    shared_bytes: u64,
) -> CubeStaging {
    let input_elems = cube_rows * specs.reduced_count;
    let out_cells = cube_rows * specs.written_per_row_count;
    let input_size = specs.input_elem.size();
    let out_size = specs.out_elem.size();
    let out_run = run_elements.min(out_cells).max(1);
    let mut writes = vec![GlobalStream::new(
        (out_cells * out_size) as u64,
        out_run * out_size,
    )];
    if let Some(indices_elem) = specs.indices_elem {
        let idx_size = indices_elem.size();
        writes.push(GlobalStream::new(
            (out_cells * idx_size) as u64,
            out_run * idx_size,
        ));
    }
    reduce_staging(
        input_elems as f64,
        vec![GlobalStream::new(
            (input_elems * input_size) as u64,
            run_elements.max(1) * input_size,
        )],
        writes,
        shared_bytes,
        0,
    )
}

fn zero_staging(specs: &ZeroSpecs, cube_rows: usize, lane_count: usize) -> CubeStaging {
    let out_cells = cube_rows * specs.written_per_row_count;
    let out_size = specs.out_elem.size();
    reduce_staging(
        0.0,
        Vec::new(),
        vec![GlobalStream::new(
            (out_cells * out_size) as u64,
            lane_count.max(1) * out_size,
        )],
        0,
        0,
    )
}

fn last_arrival_staging(
    specs: &ReduceSpecs,
    box_rows: usize,
    part: usize,
    row_lanes: usize,
    lane_count: usize,
    planes_width: usize,
    shared_bytes: u64,
) -> CubeStaging {
    let part_len = part.min(specs.reduced_count);
    let part_count = specs.reduced_count.div_ceil(part).max(1);
    let input_elems = box_rows * part_len;
    let run_elements = (planes_width * lane_count).min(specs.line_extent.max(1));
    let partial_elems = box_rows * specs.written_per_row_count * row_lanes;
    let acc_size = specs.accum_elem.size();
    let mut reads = vec![
        GlobalStream::new(
            (input_elems * specs.input_elem.size()) as u64,
            run_elements.max(1) * specs.input_elem.size(),
        ),
        GlobalStream::new(
            (partial_elems * acc_size) as u64,
            lane_count.max(1) * acc_size,
        ),
    ];
    let mut writes = vec![GlobalStream::new(
        (partial_elems * acc_size) as u64,
        lane_count.max(1) * acc_size,
    )];
    if specs.operation.carrier().carries_indices() {
        let idx_stream = GlobalStream::new(
            (partial_elems * size_of::<u32>()) as u64,
            lane_count.max(1) * size_of::<u32>(),
        );
        reads.push(idx_stream);
        writes.push(idx_stream);
    }
    let out_cells = box_rows * specs.written_per_row_count;
    writes.push(GlobalStream::new(
        ((out_cells * specs.out_elem.size()) / part_count).max(1) as u64,
        lane_count.max(1) * specs.out_elem.size(),
    ));
    if let Some(indices_elem) = specs.indices_elem {
        let idx_size = indices_elem.size();
        writes.push(GlobalStream::new(
            ((out_cells * idx_size) / part_count).max(1) as u64,
            lane_count.max(1) * idx_size,
        ));
    }
    reduce_staging(
        (input_elems + partial_elems) as f64,
        reads,
        writes,
        shared_bytes,
        1,
    )
}

fn atomic_staging(
    specs: &ReduceSpecs,
    box_rows: usize,
    part: usize,
    lane_count: usize,
    planes_width: usize,
    shared_bytes: u64,
) -> CubeStaging {
    let part_len = part.min(specs.reduced_count);
    let input_elems = box_rows * part_len;
    let run_elements = (planes_width * lane_count).min(specs.line_extent.max(1));
    let out_cells = box_rows * specs.written_per_row_count;
    reduce_staging(
        input_elems as f64,
        vec![GlobalStream::new(
            (input_elems * specs.input_elem.size()) as u64,
            run_elements.max(1) * specs.input_elem.size(),
        )],
        vec![GlobalStream::new(
            (out_cells * specs.out_elem.size()) as u64,
            lane_count.max(1) * specs.out_elem.size(),
        )],
        shared_bytes,
        out_cells as u64,
    )
}

fn dynamic_reduce_partitioning(partitioning: &Partitioning) -> Partitioning {
    let mut dynamic = [BATCH; 8];
    let mut len = 0usize;
    for dim in partitioning.space().dimensions() {
        if dim != SLOTS && len < dynamic.len() {
            dynamic[len] = dim;
            len += 1;
        }
    }
    StageExtractor::with_dynamic_dims(partitioning, &dynamic[..len])
}

fn apply_operand_binding<O: Copy + Eq>(
    vectorization: &mut Vectorization<O>,
    operand: O,
    binding: &OperandBindingSpec,
    element: ElemType,
) {
    if binding.alignment_bytes > 0 {
        let elems = (binding.alignment_bytes as usize) / element.size().max(1);
        vectorization.require(VectorRequirement::Aligned {
            operand,
            alignment: ElemAlignment::dense_rows(elems.max(1)),
        });
    } else {
        vectorization.require(VectorRequirement::Aligned {
            operand,
            alignment: binding.placement.elem_alignment,
        });
        vectorization.require(VectorRequirement::Aligned {
            operand,
            alignment: ElemAlignment::at_start(binding.placement.start_bytes, element.size()),
        });
    }
}

fn resolve_lane_count<M: Microkernel<Operand = ReduceOperand, CubeSpace = ()>>(
    hw: &Hardware,
    specs: &ReduceSpecs,
    stage: &StagePlan,
    microkernel: &M,
    extra_elements: [Option<ElemType>; 2],
) -> Result<usize, Decline> {
    let mut vectorization = Vectorization::new();
    microkernel.vectorize(&(), &mut vectorization);
    let extractor = StageExtractor::new(stage);
    let input_binding = extractor.binding(specs.input_id);
    if let Some(binding) = input_binding {
        apply_operand_binding(
            &mut vectorization,
            ReduceOperand::Input,
            binding,
            specs.input_elem,
        );
        vectorization.require(VectorRequirement::Access {
            operand: ReduceOperand::Input,
            elements: specs.line_extent,
        });
    } else {
        vectorization.require(VectorRequirement::Aligned {
            operand: ReduceOperand::Input,
            alignment: ElemAlignment::dense_rows(specs.line_extent.max(1)),
        });
    }
    if let Some(binding) = extractor.binding(specs.out_id) {
        apply_operand_binding(
            &mut vectorization,
            ReduceOperand::Out,
            binding,
            specs.out_elem,
        );
    }
    if let (Some(indices_id), Some(indices_elem)) = (specs.indices_id, specs.indices_elem)
        && let Some(binding) = extractor.binding(indices_id)
    {
        apply_operand_binding(
            &mut vectorization,
            ReduceOperand::Out,
            binding,
            indices_elem,
        );
    }
    let input_ceiling = extra_elements.into_iter().flatten().fold(
        specs.work_item().widest_line(hw).map_or_else(
            || hw.vector_ceiling(specs.input_elem),
            |cap| hw.vector_ceiling(specs.input_elem).min(cap),
        ),
        |ceiling, elem| ceiling.min(hw.vector_ceiling(elem)),
    );
    let out_ceiling = specs.indices_elem.map_or_else(
        || hw.vector_ceiling(specs.out_elem),
        |indices_elem| {
            hw.vector_ceiling(specs.out_elem)
                .min(hw.vector_ceiling(indices_elem))
        },
    );
    let lane_count = vectorization
        .width(ReduceOperand::Input, |operand| match operand {
            ReduceOperand::Input => input_ceiling,
            ReduceOperand::Out => out_ceiling,
        })
        .max(1);
    if let Some(binding) = input_binding
        && binding.alignment_bytes == 0
        && binding.placement.elem_alignment.is_stored_piece()
        && binding.placement.elem_alignment != ElemAlignment::stored_piece(lane_count)
    {
        return Err(Decline::Unserved {
            why: UNBOUND_LINES_NARROWER,
        });
    }
    Ok(lane_count)
}

fn resolve_zero_lane_count(
    hw: &Hardware,
    specs: &ZeroSpecs,
    stage: &StagePlan,
    microkernel: &UnitDirectZeroMicrokernel,
) -> usize {
    let mut vectorization = Vectorization::new();
    microkernel.vectorize(&(), &mut vectorization);
    let extractor = StageExtractor::new(stage);
    if let Some(binding) = extractor.binding(specs.out_id) {
        apply_operand_binding(
            &mut vectorization,
            ZeroOperand::Out,
            binding,
            specs.out_elem,
        );
        vectorization.require(VectorRequirement::Access {
            operand: ZeroOperand::Out,
            elements: specs.line_extent,
        });
    } else {
        vectorization.require(VectorRequirement::Aligned {
            operand: ZeroOperand::Out,
            alignment: ElemAlignment::dense_rows(specs.line_extent.max(1)),
        });
    }
    let ceiling = hw.vector_ceiling(specs.out_elem);
    vectorization.width(ZeroOperand::Out, |_| ceiling).max(1)
}

fn map_algebra(
    algebra: Algebra,
    with_indices: bool,
    space: &Space,
    input_dims: &[Dimension],
    out: &OperandSpec,
    reduce_dim: Dimension,
) -> Result<(ReduceOperation, ReduceWrites), Decline> {
    let op = match algebra {
        Algebra::Monoid(Monoid::Sum) => ReduceOperation::Sum,
        Algebra::Monoid(Monoid::Prod) => ReduceOperation::Prod,
        Algebra::Monoid(Monoid::Max) => match with_indices {
            true => ReduceOperation::ArgMax,
            false => ReduceOperation::Max,
        },
        Algebra::Monoid(Monoid::Min) => match with_indices {
            true => ReduceOperation::ArgMin,
            false => ReduceOperation::Min,
        },
        Algebra::MaxAbs => ReduceOperation::MaxAbs,
        Algebra::Or => ReduceOperation::Any,
        Algebra::And => ReduceOperation::All,
        Algebra::ArgMax => ReduceOperation::ArgMax,
        Algebra::ArgMin => ReduceOperation::ArgMin,
        Algebra::TopK | Algebra::ArgTopK => {
            let k = out
                .dims
                .last()
                .filter(|&&d| d == reduce_dim || !input_dims.contains(&d))
                .map_or(1, |&d| space.extent(d));
            if k == 0 {
                return Err(Decline::Unserved { why: EMPTY_TOP_K });
            }
            match with_indices || algebra == Algebra::ArgTopK {
                true => ReduceOperation::ArgTopK { k },
                false => ReduceOperation::TopK { k },
            }
        }
        Algebra::OnlineSoftmax | Algebra::LinearRecurrence(_) => {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_ALGEBRA,
            });
        }
    };
    let writes = match with_indices {
        false => op.writes(),
        true => match algebra {
            Algebra::Monoid(Monoid::Max | Monoid::Min)
            | Algebra::ArgMax
            | Algebra::ArgMin
            | Algebra::TopK
            | Algebra::ArgTopK => ReduceWrites::Both,
            _ => {
                return Err(Decline::Unserved {
                    why: UNSUPPORTED_INDICES,
                });
            }
        },
    };
    Ok((op, writes))
}

fn accumulator_for(operation: ReduceOperation, input: ElemType) -> ElemType {
    match operation {
        ReduceOperation::Sum | ReduceOperation::Prod | ReduceOperation::Mean => match input {
            ElemType::Float(FloatKind::F64)
            | ElemType::Int(IntKind::I64)
            | ElemType::UInt(UIntKind::U64)
            | ElemType::Index => input,
            ElemType::Float(_) => ElemType::Float(FloatKind::F32),
            ElemType::Int(_) => ElemType::Int(IntKind::I32),
            ElemType::UInt(_) => ElemType::UInt(UIntKind::U32),
            _ => input,
        },
        _ => input,
    }
}

#[cfg(test)]
mod tests {
    use cubecl::ir::{ElemType, FloatKind, UIntKind};
    use cubecl::tile::{Dimension, Monoid, Space};
    use cubek_microkernel::arrival::HypercubeArrivalGate;
    use cubek_microkernel::reduce::{ReduceOperation, ReduceWrites};
    use cubek_std::algebra::Algebra;
    use cubek_std::devices;
    use cubek_std::layout::ColumnRoles;
    use cubek_std::operand::{NodeId, OperandBindingSpec, OperandSpec, ProjectionKind, TensorId};
    use cubek_std::sink::SinkContract;

    use crate::plan::ExecutionPlan;
    use crate::planning::{
        MicrokernelNode, ProblemCompositionParts, ProblemNode, ReduceMicrokernel,
    };
    use crate::prepare::cube::CubeLaunchPreparer;
    use crate::prepare::hypercube::HypercubeLaunchPreparer;
    use crate::prepare::plane::PlaneLaunchPreparer;
    use crate::prepare::preparer::LaunchPreparer;
    use crate::prepare::unit::UnitLaunchPreparer;
    use crate::problem::{ElementaryProblem, ProblemComposition};
    use crate::settings::{
        CubeCompositionSettings, HypercubeCompositionSettings, PlaneCompositionSettings,
        ScopeSettings, UnitCompositionSettings,
    };

    use super::{INVALID_RUNTIME_K, ReduceSpecs, UNSUPPORTED_INDICES};

    const F32: ElemType = ElemType::Float(FloatKind::F32);
    const U32: ElemType = ElemType::UInt(UIntKind::U32);
    const R: Dimension = Dimension(0);
    const K: Dimension = Dimension(1);
    const S: Dimension = Dimension(2);

    fn tensor(id: u16, dims: &[Dimension]) -> OperandSpec {
        OperandSpec {
            id: TensorId::new(id),
            dims: dims.to_vec(),
            projection: ProjectionKind::Direct,
            roles: ColumnRoles::Single,
            is_scalar: false,
        }
    }

    fn scalar(id: u16) -> OperandSpec {
        OperandSpec {
            id: TensorId::new(id),
            dims: Vec::new(),
            projection: ProjectionKind::Direct,
            roles: ColumnRoles::Single,
            is_scalar: true,
        }
    }

    fn f32_pair_bindings() -> [OperandBindingSpec; 2] {
        [
            OperandBindingSpec::plain(TensorId::new(0), F32),
            OperandBindingSpec::plain(TensorId::new(1), F32),
        ]
    }

    fn sum_composition(rows: usize, cols: usize) -> ProblemComposition {
        ProblemComposition::from_parts(ProblemCompositionParts {
            space: Space::new(&[(R, rows), (K, cols)]),
            operands: vec![tensor(0, &[R, K]), tensor(1, &[R])],
            nodes: vec![ProblemNode {
                id: NodeId::new(0),
                problem: ElementaryProblem::Reduce {
                    algebra: Algebra::Monoid(Monoid::Sum),
                    dims: vec![K],
                    runtime_k_input: None,
                },
                inputs: vec![TensorId::new(0)],
                outputs: vec![TensorId::new(1)],
                subspace_dims: vec![R, K],
            }],
            inputs: vec![TensorId::new(0)],
            outputs: vec![TensorId::new(1)],
            dynamic_dims: vec![R, K],
        })
    }

    fn topk_composition(
        rows: usize,
        cols: usize,
        k: usize,
        runtime_k: Option<ElemType>,
        with_indices: bool,
    ) -> (ProblemComposition, Vec<OperandBindingSpec>) {
        let mut operands = vec![tensor(0, &[R, K]), tensor(1, &[R, S])];
        let mut bindings = vec![
            OperandBindingSpec::plain(TensorId::new(0), F32),
            OperandBindingSpec::plain(TensorId::new(1), F32),
        ];
        let mut inputs = vec![TensorId::new(0)];
        let mut outputs = vec![TensorId::new(1)];
        let mut runtime_k_input = None;
        if let Some(elem) = runtime_k {
            operands.push(scalar(2));
            bindings.push(OperandBindingSpec::plain(TensorId::new(2), elem));
            inputs.push(TensorId::new(2));
            runtime_k_input = Some(TensorId::new(2));
        }
        if with_indices {
            operands.push(tensor(3, &[R, S]));
            bindings.push(OperandBindingSpec::plain(TensorId::new(3), U32));
            outputs.push(TensorId::new(3));
        }
        (
            ProblemComposition::from_parts(ProblemCompositionParts {
                space: Space::new(&[(R, rows), (K, cols), (S, k)]),
                operands,
                nodes: vec![ProblemNode {
                    id: NodeId::new(0),
                    problem: ElementaryProblem::Reduce {
                        algebra: Algebra::TopK,
                        dims: vec![K],
                        runtime_k_input,
                    },
                    inputs: inputs.clone(),
                    outputs: outputs.clone(),
                    subspace_dims: vec![R, K, S],
                }],
                inputs,
                outputs,
                dynamic_dims: vec![R, K],
            }),
            bindings,
        )
    }

    #[test]
    fn sum_prepares_across_all_four_scopes_and_ignores_dynamic_extents() {
        let hw = devices::h100();
        let bindings = f32_pair_bindings();
        let stage_a = ExecutionPlan::plan(&hw, sum_composition(4, 256), &bindings)
            .expect("compiles")
            .stages()[0]
            .clone();
        let stage_b = ExecutionPlan::plan(&hw, sum_composition(32, 1024), &bindings)
            .expect("compiles")
            .stages()[0]
            .clone();
        assert!(stage_a.problem.has_reduction());

        let unit = UnitLaunchPreparer::new();
        let u_s = ScopeSettings::Unit(UnitCompositionSettings::DEFAULT);
        assert!(!unit.prepare_settings(&hw, &stage_a).is_empty());
        let u_a = unit.prepare(&hw, &stage_a, &u_s, None).expect("unit");
        let u_b = unit.prepare(&hw, &stage_b, &u_s, None).expect("unit");
        assert!(matches!(
            u_a.blueprint.node_at(0),
            Some(MicrokernelNode::Reduce(ReduceMicrokernel::UnitDirect(_)))
        ));
        assert_eq!(u_a.blueprint, u_b.blueprint);

        let plane = PlaneLaunchPreparer::new();
        let p_s = ScopeSettings::Plane(PlaneCompositionSettings::DEFAULT);
        assert!(!plane.prepare_settings(&hw, &stage_a).is_empty());
        let p_a = plane.prepare(&hw, &stage_a, &p_s, None).expect("plane");
        assert!(matches!(
            p_a.blueprint.node_at(0),
            Some(MicrokernelNode::Reduce(ReduceMicrokernel::PlaneShuffle(_)))
        ));

        let cube = CubeLaunchPreparer::new();
        let c_s = ScopeSettings::Cube(CubeCompositionSettings::DEFAULT);
        assert!(!cube.prepare_settings(&hw, &stage_a).is_empty());
        let c_a = cube.prepare(&hw, &stage_a, &c_s, None).expect("cube");
        assert!(matches!(
            c_a.blueprint.node_at(0),
            Some(MicrokernelNode::Reduce(ReduceMicrokernel::CubeStaged(_)))
        ));

        let hc = HypercubeLaunchPreparer::new();
        let h_s = ScopeSettings::Hypercube(HypercubeCompositionSettings::DEFAULT);
        assert!(!hc.prepare_settings(&hw, &stage_a).is_empty());
        let h_a = hc.prepare(&hw, &stage_a, &h_s, None).expect("hypercube");
        assert!(matches!(
            h_a.blueprint.node_at(0),
            Some(MicrokernelNode::Reduce(
                ReduceMicrokernel::HypercubeLastArrival(_)
            ))
        ));
        assert!(h_a.workspace_bytes > 0);
    }

    #[test]
    fn unit_prepares_without_features_while_plane_cube_and_hypercube_decline() {
        let hw = devices::wgpu_no_subgroups();
        let stage = ExecutionPlan::plan(&hw, sum_composition(4, 128), &f32_pair_bindings())
            .expect("compiles")
            .stages()[0]
            .clone();

        assert!(
            UnitLaunchPreparer::new()
                .prepare(
                    &hw,
                    &stage,
                    &ScopeSettings::Unit(UnitCompositionSettings::DEFAULT),
                    None
                )
                .is_ok()
        );
        assert!(
            PlaneLaunchPreparer::new()
                .prepare(
                    &hw,
                    &stage,
                    &ScopeSettings::Plane(PlaneCompositionSettings::DEFAULT),
                    None
                )
                .is_err()
        );
        assert!(
            CubeLaunchPreparer::new()
                .prepare(
                    &hw,
                    &stage,
                    &ScopeSettings::Cube(CubeCompositionSettings::DEFAULT),
                    None
                )
                .is_err()
        );
    }

    #[test]
    fn hypercube_checks_cube_meeting_support() {
        let mut hw = devices::h100();
        devices::features(&mut hw).device_memory_scope = false;
        let max_comp = ProblemComposition::from_parts(ProblemCompositionParts {
            space: Space::new(&[(R, 4), (K, 512)]),
            operands: vec![tensor(0, &[R, K]), tensor(1, &[R])],
            nodes: vec![ProblemNode {
                id: NodeId::new(0),
                problem: ElementaryProblem::Reduce {
                    algebra: Algebra::Monoid(Monoid::Max),
                    dims: vec![K],
                    runtime_k_input: None,
                },
                inputs: vec![TensorId::new(0)],
                outputs: vec![TensorId::new(1)],
                subspace_dims: vec![R, K],
            }],
            inputs: vec![TensorId::new(0)],
            outputs: vec![TensorId::new(1)],
            dynamic_dims: vec![R, K],
        });
        let stage = ExecutionPlan::plan(&hw, max_comp, &f32_pair_bindings())
            .expect("compiles")
            .stages()[0]
            .clone();
        let err = HypercubeLaunchPreparer::new()
            .prepare(
                &hw,
                &stage,
                &ScopeSettings::Hypercube(HypercubeCompositionSettings::DEFAULT),
                None,
            )
            .expect_err("max hypercube requires cube meeting");
        assert_eq!(err, HypercubeArrivalGate::CUBE_MEETING_UNSUPPORTED);
    }

    #[test]
    fn topk_with_runtime_k_and_indices_extracts_and_prepares() {
        let hw = devices::h100();
        let (topk_comp, topk_bindings) = topk_composition(4, 64, 4, Some(U32), true);
        let stage = ExecutionPlan::plan(&hw, topk_comp, &topk_bindings)
            .expect("compiles")
            .stages()[0]
            .clone();
        assert!(stage.problem.has_selection());
        let specs = ReduceSpecs::extract(&stage).expect("extracts topk");
        assert_eq!(specs.operation, ReduceOperation::ArgTopK { k: 4 });
        assert_eq!(specs.writes, ReduceWrites::Both);
        assert!(specs.has_runtime_k);
        assert_eq!(specs.indices_elem, Some(U32));
        assert!(
            UnitLaunchPreparer::new()
                .prepare(
                    &hw,
                    &stage,
                    &ScopeSettings::Unit(UnitCompositionSettings::DEFAULT),
                    None
                )
                .is_ok()
        );

        let (bad_comp, bad_bindings) = topk_composition(4, 64, 4, Some(F32), false);
        let bad_k = ExecutionPlan::plan(&hw, bad_comp, &bad_bindings)
            .expect("compiles")
            .stages()[0]
            .clone();
        assert_eq!(
            ReduceSpecs::extract(&bad_k).err(),
            Some(cubecl::tile::launch::Decline::Unserved {
                why: INVALID_RUNTIME_K
            })
        );
    }

    #[test]
    fn sum_with_two_outputs_declines_indices_and_sink_contract_enforced() {
        let hw = devices::h100();
        let bad = ProblemComposition::from_parts(ProblemCompositionParts {
            space: Space::new(&[(R, 4), (K, 32)]),
            operands: vec![tensor(0, &[R, K]), tensor(1, &[R]), tensor(2, &[R])],
            nodes: vec![ProblemNode {
                id: NodeId::new(0),
                problem: ElementaryProblem::Reduce {
                    algebra: Algebra::Monoid(Monoid::Sum),
                    dims: vec![K],
                    runtime_k_input: None,
                },
                inputs: vec![TensorId::new(0)],
                outputs: vec![TensorId::new(1), TensorId::new(2)],
                subspace_dims: vec![R, K],
            }],
            inputs: vec![TensorId::new(0)],
            outputs: vec![TensorId::new(1), TensorId::new(2)],
            dynamic_dims: vec![R, K],
        });
        let bad_bindings = [
            OperandBindingSpec::plain(TensorId::new(0), F32),
            OperandBindingSpec::plain(TensorId::new(1), F32),
            OperandBindingSpec::plain(TensorId::new(2), U32),
        ];
        let bad_stage = ExecutionPlan::plan(&hw, bad, &bad_bindings)
            .expect("compiles")
            .stages()[0]
            .clone();
        assert_eq!(
            ReduceSpecs::extract(&bad_stage).err(),
            Some(cubecl::tile::launch::Decline::Unserved {
                why: UNSUPPORTED_INDICES
            })
        );

        let stage = ExecutionPlan::plan(&hw, sum_composition(4, 64), &f32_pair_bindings())
            .expect("compiles")
            .stages()[0]
            .clone();
        let tight = SinkContract {
            max_total_unit_count: Some(1),
            ..SinkContract::default()
        };
        assert!(
            UnitLaunchPreparer::new()
                .prepare(
                    &hw,
                    &stage,
                    &ScopeSettings::Unit(UnitCompositionSettings::DEFAULT),
                    Some(&tight)
                )
                .is_err()
        );
    }

    #[test]
    fn mean_reads_accumulator_elem_from_count_when_mid_unbound() {
        let hw = devices::h100();
        let mut comp = ProblemComposition::new(Space::new(&[(R, 4), (K, 32)]));
        let input = comp.input(&[R, K]);
        let count = comp.scalar();
        let sum = comp.reduce(input, Monoid::Sum, &[K]);
        let mean = comp.map(crate::problem::MapOp::Div, &[sum, count]);
        comp.output(mean);
        let bindings = [
            OperandBindingSpec::plain(input, ElemType::Float(FloatKind::F16)),
            OperandBindingSpec::plain(count, ElemType::Float(FloatKind::F64)),
            OperandBindingSpec::plain(mean, ElemType::Float(FloatKind::F16)),
        ];
        let stage = ExecutionPlan::plan(&hw, comp, &bindings)
            .expect("mean plan")
            .stages()[0]
            .clone();
        let specs = ReduceSpecs::extract(&stage).expect("mean specs");
        assert_eq!(specs.operation, ReduceOperation::Mean);
        assert_eq!(specs.accum_elem, ElemType::Float(FloatKind::F64));
    }
}
