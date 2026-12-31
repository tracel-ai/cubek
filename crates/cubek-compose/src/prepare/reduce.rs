//! Shared pure extraction and preparation helpers for standalone reduction and zero-fill stages
//! across all four execution scopes.

use cubecl::features::TypeUsage;
use cubecl::ir::{ElemType, FloatKind, IntKind, Type, UIntKind, features::AtomicUsage};
use cubecl::tile::launch::{Decline, VectorRequirement, Vectorization};
use cubecl::tile::layout::ElemAlignment;
use cubecl::tile::space::{CubeOrder, PlaneOrder, UnitCube};
use cubecl::tile::{Dimension, Monoid, Partitioning, Space};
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
use cubek_std::operand::{OperandSpec, TensorId};
use cubek_std::routine::{CubeResources, Grid};
use cubek_std::scope::Scope;
use cubek_std::sink::SinkContract;

use crate::planning::{MapMicrokernel, MicrokernelNode, ProblemNode, ReduceMicrokernel, StagePlan};
use crate::prepare::extract::{StageExtractor, StageLaunch};
use crate::prepare::row_store::RowStorePreparer;
use crate::prepare::stage::PreparedStage;
use crate::prepare::workspace::{WorkspaceLayout, WorkspacePolicy};
use crate::problem::MapOp;
use crate::settings::{
    CubeCompositionSettings, HypercubeCompositionSettings, HypercubeReduceMode,
    PlaneCompositionSettings, UnitCompositionSettings,
};

const UNSUPPORTED_REDUCE: &str = "stage does not match a standalone single-axis reduction";
const UNSUPPORTED_ZERO: &str = "stage does not match a standalone zero-fill map";
const UNSUPPORTED_ALGEBRA: &str = "reduction algebra is not served by the reduce microkernels";
const UNSUPPORTED_INDICES: &str = "the operation keeps no indices to write beside its values";
const TILED_OPERAND_UNSUPPORTED: &str = "reduce kernels do not serve storage-tiled operands";
const NON_NUMERIC_OPERAND: &str = "reduce operands must be numeric elements (not bool or complex)";
const NO_BUFFER_USAGE: &str = "the device does not support this operand element in buffers";
const NO_ARITHMETIC_USAGE: &str = "the device does not support arithmetic on this element";
const MEAN_DIVISOR_OVERFLOW: &str =
    "the reduced axis length overflows the integer mean accumulator divisor";
const INDEXED_PAST_32_BITS: &str =
    "an indexed reduction cannot address more than u32::MAX elements along one row";
const INDEX_OUTPUT_OVERFLOW: &str =
    "the reduced axis length exceeds the maximum value representable by the index output type";
const INVALID_RUNTIME_K: &str = "top-k runtime_k_input must reference a scalar integer operand";
const EMPTY_TOP_K: &str = "top-k reduction requires a slot extent of at least one";
const EMPTY_REDUCE_EXTENT: &str = "reduction requires a non-empty reduced dimension";
const ZERO_UNIT_LINES: &str = "hypercube reduction unit_line_count must be at least one";
const NO_ATOMIC_ADD: &str = "the device has no atomic add for the output's element";
const NO_U32_ATOMIC_COUNTER: &str =
    "the device does not support atomic add and load/store on u32 arrival counters";
const ROW_PAST_32_BITS: &str = "a row split across cubes holds more values than 32 bits count";
const WRITES_NO_PARTIALS: &str =
    "the problem writes no partials, which the last-arrival hypercube's parts meet through";
const PARTIALS_TOO_SHORT: &str =
    "the partials' buffers hold fewer cells than the parts the rows are split into";
const UNBOUND_LINES_NARROWER: &str =
    "the microkernel reads narrower lines than the caller's input is stated at";
const NO_DRAIN_ATOMICS: u64 = 0;
const ONE_DRAIN_ATOMIC: u64 = 1;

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
    /// Secondary indices output operand id and storage element type, when present.
    pub indices: Option<(TensorId, ElemType)>,
    /// Input storage element type.
    pub input_elem: ElemType,
    /// Accumulator element type.
    pub accum_elem: ElemType,
    /// Primary output element type.
    pub out_elem: ElemType,
    /// Whether the reduced dimension is innermost (contiguous) in the input tensor.
    pub reduced_is_innermost: bool,
    /// Whether any operand buffer uses hardware storage tiling.
    pub has_tiled_operand: bool,
}

impl ReduceSpecs {
    /// Builds the canonical [`ReduceWorkItem`] for this stage.
    pub fn work_item(&self) -> ReduceWorkItem {
        ReduceWorkItem {
            operation: self.operation,
            input: self.input_elem,
            accumulator: self.accum_elem,
            lines_along: if self.reduced_is_innermost {
                REDUCED
            } else {
                BATCH
            },
            writes: self.writes,
        }
    }

    /// Returns whether the reduction carrier propagates element indices alongside values.
    pub fn carries_indices(&self) -> bool {
        self.operation.carrier().carries_indices()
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
    /// node with a supported [`Algebra`] nor a `Reduce(Monoid::Sum)` followed by `DivExtent`, or
    /// if its output arity or optional `runtime_k_input` is unsupported.
    pub fn extract(stage: &StagePlan) -> Result<Self, Decline> {
        let extractor = StageExtractor::new(stage);
        if let Some(mean) = match_mean_nodes(stage) {
            return extract_mean(stage, extractor, mean);
        }
        let node = extractor.single_node(UNSUPPORTED_REDUCE)?;
        extract_single_reduce(stage, extractor, node)
    }

    /// Returns whether `stage` is a standalone reduction node or a fused `Reduce(Monoid::Sum)` +
    /// mean division pair.
    pub fn is_standalone(stage: &StagePlan) -> bool {
        stage
            .problem
            .sole_node()
            .is_some_and(|node| node.problem.as_reduce().is_some())
            || match_mean_nodes(stage).is_some()
    }

    /// Returns whether `stage` is a standalone single-output [`MapOp::Zero`] fill node.
    pub fn is_zero(stage: &StagePlan) -> bool {
        stage.problem.sole_node().is_some_and(|node| {
            node.problem.as_map() == Some(MapOp::Zero)
                && node.inputs.is_empty()
                && node.sole_output().is_some()
        })
    }
}

impl ReduceSpecs {
    /// Returns the number of batch rows covered by one owner box at `lane_count`.
    fn box_rows(&self, lane_count: usize) -> usize {
        if self.reduced_is_innermost {
            1
        } else {
            lane_count
        }
    }

    /// The values `units` units of a cube walk to reduce `boxes` boxes of rows side by side, read
    /// `lane_count` values a line: each walks as many lines as any other, whether the row or the
    /// rows end before it.
    fn walked_value_count(&self, units: usize, boxes: usize, lane_count: usize) -> usize {
        let row_lanes = if self.reduced_is_innermost {
            lane_count
        } else {
            1
        };
        let box_units = (units / boxes.max(1)).max(1);
        let lines = self.reduced_count.div_ceil(box_units * row_lanes);
        (units * lane_count).saturating_mul(lines)
    }

    /// The run of a plane of `width` units that reduces one box of rows together, read
    /// `lane_count` values a line.
    fn owner_run(&self, width: usize, lane_count: usize) -> PlaneRun {
        let values = clamped_run_elements(width, lane_count, self.line_extent);
        PlaneRun {
            input: values,
            out: values,
        }
    }

    /// The run of a plane of `width` units that each reduce a box of rows of their own, one box
    /// after the next: whole rows where a line lies along them.
    fn unit_plane_run(&self, width: usize, lane_count: usize) -> PlaneRun {
        let out = width * self.box_rows(lane_count) * self.written_per_row_count;
        match self.reduced_is_innermost {
            true => PlaneRun {
                input: width.saturating_mul(self.reduced_count),
                out,
            },
            false => PlaneRun {
                input: clamped_run_elements(width, lane_count, self.line_extent),
                out,
            },
        }
    }
}

/// The consecutive values a plane touches of each operand over its cube's walk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PlaneRun {
    input: usize,
    out: usize,
}

fn match_mean_nodes(stage: &StagePlan) -> Option<(Dimension, [TensorId; 3])> {
    let [reduce_node, div_node] = stage.problem.nodes() else {
        return None;
    };
    let reduce = reduce_node.problem.as_reduce()?;
    let (Algebra::Monoid(Monoid::Sum), None, [reduce_dim]) =
        (reduce.algebra, reduce.runtime_k_input, reduce.dims)
    else {
        return None;
    };
    let (input_id, mid_id) = reduce_node.unary_io()?;
    let (lhs_id, out_id) = div_node.unary_io()?;
    let is_matching_div = lhs_id == mid_id
        && stage.problem.has_only_output(out_id)
        && div_node.problem.as_map() == Some(MapOp::DivExtent { dim: *reduce_dim });
    is_matching_div.then_some((*reduce_dim, [input_id, mid_id, out_id]))
}

fn extract_mean(
    stage: &StagePlan,
    extractor: StageExtractor<'_>,
    (reduce_dim, [input_id, mid_id, out_id]): (Dimension, [TensorId; 3]),
) -> Result<ReduceSpecs, Decline> {
    let input_op = extractor.extract_operand(input_id, UNSUPPORTED_REDUCE)?;
    let _mid = extractor.extract_operand(mid_id, UNSUPPORTED_REDUCE)?;
    let out_op = extractor.extract_operand(out_id, UNSUPPORTED_REDUCE)?;
    let input_binding = input_op.binding_or(UNSUPPORTED_REDUCE)?;
    let out_binding = out_op.binding_or(UNSUPPORTED_REDUCE)?;
    let accum_elem = out_binding
        .accumulator_elem
        .or_else(|| {
            extractor
                .binding(mid_id)
                .map(|binding| binding.storage_elem)
        })
        .unwrap_or_else(|| accumulator_for(ReduceOperation::Mean, input_binding.storage_elem));
    build_reduce_specs(
        stage.problem.space(),
        &input_op.spec.dims,
        reduce_dim,
        ReduceOperation::Mean,
        ReduceWrites::Values,
        input_id,
        out_id,
        None,
        input_binding.storage_elem,
        accum_elem,
        out_binding.storage_elem,
        input_binding.is_tiled || out_binding.is_tiled,
    )
}

fn extract_single_reduce(
    stage: &StagePlan,
    extractor: StageExtractor<'_>,
    node: &ProblemNode,
) -> Result<ReduceSpecs, Decline> {
    let reduce = node.problem.as_reduce().ok_or(Decline::Unserved {
        why: UNSUPPORTED_REDUCE,
    })?;
    let [reduce_dim] = <[Dimension; 1]>::try_from(reduce.dims).map_err(|_| Decline::Unserved {
        why: UNSUPPORTED_REDUCE,
    })?;
    let &input_id = node.inputs.first().ok_or(Decline::Unserved {
        why: UNSUPPORTED_REDUCE,
    })?;
    if stage.problem.outputs() != node.outputs.as_slice() {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_REDUCE,
        });
    }
    let input_op = extractor.extract_operand(input_id, UNSUPPORTED_REDUCE)?;
    let input_binding = input_op.binding_or(UNSUPPORTED_REDUCE)?;
    validate_runtime_k(extractor, reduce.runtime_k_input)?;
    let (out_id, maybe_idx_id) = split_reduce_outputs(&node.outputs)?;
    let out_op = extractor.extract_operand(out_id, UNSUPPORTED_REDUCE)?;
    let out_binding = out_op.binding_or(UNSUPPORTED_REDUCE)?;
    let (indices, idx_tiled) = match maybe_idx_id {
        None => (None, false),
        Some(idx_id) => extract_index_output(extractor, idx_id)?,
    };
    let space = stage.problem.space();
    if space.extent(reduce_dim) == 0 {
        return Err(Decline::Unserved {
            why: EMPTY_REDUCE_EXTENT,
        });
    }
    let (operation, writes) = map_algebra(
        reduce.algebra,
        indices.is_some(),
        space,
        &input_op.spec.dims,
        out_op.spec,
        reduce_dim,
    )?;
    let accum_elem = out_binding
        .accumulator_elem
        .unwrap_or_else(|| accumulator_for(operation, input_binding.storage_elem));
    build_reduce_specs(
        space,
        &input_op.spec.dims,
        reduce_dim,
        operation,
        writes,
        input_id,
        out_id,
        indices,
        input_binding.storage_elem,
        accum_elem,
        out_binding.storage_elem,
        input_binding.is_tiled || out_binding.is_tiled || idx_tiled,
    )
}

fn split_reduce_outputs(outputs: &[TensorId]) -> Result<(TensorId, Option<TensorId>), Decline> {
    match *outputs {
        [out_id] => Ok((out_id, None)),
        [val_id, idx_id] => Ok((val_id, Some(idx_id))),
        _ => Err(Decline::Unserved {
            why: UNSUPPORTED_REDUCE,
        }),
    }
}

fn extract_index_output(
    extractor: StageExtractor<'_>,
    idx_id: TensorId,
) -> Result<(Option<(TensorId, ElemType)>, bool), Decline> {
    let idx_binding = extractor
        .extract_operand(idx_id, UNSUPPORTED_REDUCE)?
        .binding_or(UNSUPPORTED_REDUCE)?;
    Ok((
        Some((idx_id, idx_binding.storage_elem)),
        idx_binding.is_tiled,
    ))
}

#[allow(clippy::too_many_arguments, reason = "internal ReduceSpecs builder")]
fn build_reduce_specs(
    space: &Space,
    input_dims: &[Dimension],
    reduce_dim: Dimension,
    operation: ReduceOperation,
    writes: ReduceWrites,
    input_id: TensorId,
    out_id: TensorId,
    indices: Option<(TensorId, ElemType)>,
    input_elem: ElemType,
    accum_elem: ElemType,
    out_elem: ElemType,
    has_tiled_operand: bool,
) -> Result<ReduceSpecs, Decline> {
    let reduced_count = space.extent(reduce_dim);
    if reduced_count == 0 {
        return Err(Decline::Unserved {
            why: EMPTY_REDUCE_EXTENT,
        });
    }
    Ok(ReduceSpecs {
        row_count: count_rows(space, input_dims, reduce_dim),
        reduced_count,
        written_per_row_count: operation.written_per_row(),
        line_extent: input_dims.last().map_or(1, |&d| space.extent(d)),
        operation,
        writes,
        input_id,
        out_id,
        indices,
        input_elem,
        accum_elem,
        out_elem,
        reduced_is_innermost: input_dims.last().copied() == Some(reduce_dim),
        has_tiled_operand,
    })
}

fn validate_runtime_k(
    extractor: StageExtractor<'_>,
    runtime_k_input: Option<TensorId>,
) -> Result<(), Decline> {
    let Some(k_id) = runtime_k_input else {
        return Ok(());
    };
    let k_op = extractor.extract_operand(k_id, UNSUPPORTED_REDUCE)?;
    k_op.require_scalar_int(INVALID_RUNTIME_K)?;
    Ok(())
}

fn extent_or_one(space: &Space, present: bool, dim: Dimension) -> usize {
    if present { space.extent(dim) } else { 1 }
}

fn count_rows(space: &Space, input_dims: &[Dimension], reduce_dim: Dimension) -> usize {
    input_dims
        .iter()
        .filter(|&&d| d != reduce_dim)
        .fold(1usize, |acc, &d| acc.saturating_mul(space.extent(d)))
}

/// Pure launch preparer for standalone single-axis reduction and zero-fill stages across all four
/// scopes.
pub struct ReducePreparer;

impl ReducePreparer {
    /// Prepares a unit-scope standalone reduction stage.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] when settings, hardware admission, operand extraction, or the
    /// sink contract are declined on `hw`.
    pub fn prepare_unit(
        hw: &Hardware,
        stage: &StagePlan,
        settings: &UnitCompositionSettings,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        let specs = ReduceSpecs::extract(stage)?;
        plan_admission(hw, &specs)?;
        let item = specs.work_item();
        let microkernel =
            UnitDirectReduceMicrokernel::best(hw, &item, &UnitDirectReduceMicrokernelSettings)?;
        let lane_count =
            resolve_lane_count(hw, &specs, stage, &microkernel, [None, None], [None, None])?;
        let (plane_width, unit_cube) = clamped_unit_cube(hw, settings.units_per_cube_count);
        let partitioning = StageExtractor::unit_partitioning(
            specs.space(),
            &specs.owner_box(lane_count),
            &[BATCH],
            unit_cube,
        );
        let box_rows = specs.box_rows(lane_count);
        finalize_reduce_stage(
            hw,
            stage,
            contract,
            include_estimate,
            StageLaunch {
                scope: Scope::Unit,
                partitioning,
                resources: CubeResources {
                    plane_width,
                    shared_memory: 0,
                },
                lane_count,
                output_element_count: specs.output_element_count(),
                out_elem_size_bytes: specs.out_elem.size().max(1),
                supports_sink: false,
                workspace_layout: None,
            },
            MicrokernelNode::Reduce(ReduceMicrokernel::UnitDirect(microkernel)),
            |grid, estimate| {
                microkernel.estimate(&item, &(), grid.planes(), estimate);
                let units = grid.launch.units_per_cube() as usize;
                estimate.staging = Some(whole_row_staging(
                    &specs,
                    clamped_cube_rows(units, box_rows, specs.row_count),
                    specs.walked_value_count(units, units, lane_count),
                    specs.unit_plane_run(plane_width as usize, lane_count),
                    0,
                ));
            },
        )
    }

    /// Prepares a unit-scope standalone zero-fill stage for a reduction output or arrival buffer.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] when settings, hardware admission, operand extraction, or the
    /// sink contract are declined on `hw`.
    pub fn prepare_unit_zero(
        hw: &Hardware,
        stage: &StagePlan,
        settings: &UnitCompositionSettings,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        let extractor = StageExtractor::new(stage);
        let node = extractor.single_node(UNSUPPORTED_ZERO)?;
        let out_id = node
            .sole_output()
            .filter(|_| node.inputs.is_empty() && node.problem.as_map() == Some(MapOp::Zero))
            .ok_or(Decline::Unserved {
                why: UNSUPPORTED_ZERO,
            })?;
        let out_op = extractor.extract_operand(out_id, UNSUPPORTED_ZERO)?;
        let out_dims = out_op.spec.dims.as_slice();
        let Some(&last_dim) = out_dims.last() else {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_ZERO,
            });
        };
        let out_binding = out_op.binding_or(UNSUPPORTED_ZERO)?;
        if out_binding.is_tiled {
            return Err(Decline::Unserved {
                why: TILED_OPERAND_UNSUPPORTED,
            });
        }
        let out_elem = out_binding.storage_elem;
        check_numeric_usage(hw, out_elem, TypeUsage::Buffer, NO_BUFFER_USAGE)?;

        let space = stage.problem.space();
        let written_per_row_count = extent_or_one(space, out_dims.contains(&SLOTS), SLOTS);
        let reduced_count = extent_or_one(space, space.contains(REDUCED), REDUCED);
        let row_count = count_rows(space, out_dims, SLOTS);
        let batch_is_innermost = last_dim != SLOTS;
        let line_extent = extent_or_one(space, batch_is_innermost, last_dim);

        let microkernel =
            UnitDirectZeroMicrokernel::best(hw, &(), &UnitDirectZeroMicrokernelSettings)?;
        let mut vectorization = Vectorization::new();
        microkernel.vectorize(&(), &mut vectorization);
        extractor.apply_line_binding_alignment(
            &mut vectorization,
            ZeroOperand::Out,
            out_id,
            out_elem,
            line_extent,
        );
        let ceiling = hw.vector_ceiling(out_elem);
        let lane_count = vectorization.width(ZeroOperand::Out, |_| ceiling).max(1);
        let box_rows = if batch_is_innermost { lane_count } else { 1 };
        let (plane_width, unit_cube) = clamped_unit_cube(hw, settings.units_per_cube_count);
        let work_space = Space::new(&[
            (BATCH, row_count),
            (REDUCED, reduced_count),
            (SLOTS, written_per_row_count),
        ]);
        let partitioning = StageExtractor::unit_partitioning(
            work_space,
            &[(BATCH, box_rows), (SLOTS, written_per_row_count)],
            &[BATCH],
            unit_cube,
        );
        let out_size = out_elem.size();
        finalize_reduce_stage(
            hw,
            stage,
            contract,
            include_estimate,
            StageLaunch {
                scope: Scope::Unit,
                partitioning,
                resources: CubeResources {
                    plane_width,
                    shared_memory: 0,
                },
                lane_count,
                output_element_count: row_count.saturating_mul(written_per_row_count),
                out_elem_size_bytes: out_size.max(1),
                supports_sink: false,
                workspace_layout: None,
            },
            MicrokernelNode::Map(MapMicrokernel::UnitZero(microkernel)),
            |grid, estimate| {
                microkernel.estimate(&(), &(), grid.planes(), estimate);
                let cube_rows =
                    clamped_cube_rows(grid.launch.units_per_cube() as usize, box_rows, row_count);
                let out_cells = cube_rows * written_per_row_count;
                estimate.staging = Some(RowStorePreparer::cube_staging_plain(
                    0.0,
                    Vec::new(),
                    vec![GlobalStream::new(
                        (out_cells * out_size) as u64,
                        lane_count.max(1) * out_size,
                    )],
                ));
            },
        )
    }

    /// Prepares a plane-scope standalone reduction stage.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] when settings, hardware admission, plane features, or the
    /// sink contract are declined on `hw`.
    pub fn prepare_plane(
        hw: &Hardware,
        stage: &StagePlan,
        settings: &PlaneCompositionSettings,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        let specs = ReduceSpecs::extract(stage)?;
        plan_admission(hw, &specs)?;
        let item = specs.work_item();
        let microkernel =
            PlaneShuffleReduceMicrokernel::best(hw, &item, &PlaneShuffleReduceMicrokernelSettings)?;
        let lane_count =
            resolve_lane_count(hw, &specs, stage, &microkernel, [None, None], [None, None])?;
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
        finalize_reduce_stage(
            hw,
            stage,
            contract,
            include_estimate,
            StageLaunch {
                scope: Scope::Plane,
                partitioning: Partitioning::new(specs.space(), levels),
                resources: CubeResources {
                    plane_width: microkernel.lanes() as u32,
                    shared_memory: 0,
                },
                lane_count,
                output_element_count: specs.output_element_count(),
                out_elem_size_bytes: specs.out_elem.size().max(1),
                supports_sink: false,
                workspace_layout: None,
            },
            MicrokernelNode::Reduce(ReduceMicrokernel::PlaneShuffle(microkernel)),
            |grid, estimate| {
                let planes = grid.planes();
                microkernel.estimate(&item, &(), planes, estimate);
                let boxes = planes.count * microkernel.lines_across();
                let units = planes.count * microkernel.lanes();
                estimate.staging = Some(whole_row_staging(
                    &specs,
                    clamped_cube_rows(boxes, box_rows, specs.row_count),
                    specs.walked_value_count(units, boxes, lane_count),
                    specs.owner_run(microkernel.lanes(), lane_count),
                    0,
                ));
            },
        )
    }

    /// Prepares a cube-scope standalone reduction stage.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] when settings, hardware admission, plane features, shared
    /// memory, or the sink contract are declined on `hw`.
    pub fn prepare_cube(
        hw: &Hardware,
        stage: &StagePlan,
        settings: &CubeCompositionSettings,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        let specs = ReduceSpecs::extract(stage)?;
        plan_admission(hw, &specs)?;
        let item = specs.work_item();
        let mk_settings = CubeStagedReduceMicrokernelSettings {
            plane_count: settings.planes_per_cube_count as usize,
        };
        let microkernel = CubeStagedReduceMicrokernel::best(hw, &item, &mk_settings)?;
        let lane_count =
            resolve_lane_count(hw, &specs, stage, &microkernel, [None, None], [None, None])?;
        let microkernel = microkernel.across_rows(hw, lane_count, specs.row_count);
        let levels = microkernel
            .levels(&specs.owner_box(lane_count))
            .cubes(&[BATCH])
            .build();
        let shared_memory = microkernel.shared_memory_bytes_at_lane_count(lane_count);
        let box_rows = specs.box_rows(lane_count);
        finalize_reduce_stage(
            hw,
            stage,
            contract,
            include_estimate,
            StageLaunch {
                scope: Scope::Cube,
                partitioning: Partitioning::new(specs.space(), levels),
                resources: CubeResources {
                    plane_width: microkernel.launch_plane_width() as u32,
                    shared_memory,
                },
                lane_count,
                output_element_count: specs.output_element_count(),
                out_elem_size_bytes: specs.out_elem.size().max(1),
                supports_sink: false,
                workspace_layout: None,
            },
            MicrokernelNode::Reduce(ReduceMicrokernel::CubeStaged(microkernel)),
            |grid, estimate| {
                let planes = grid.planes();
                microkernel.estimate(&item, &(), planes, estimate);
                let boxes = microkernel.lines_across();
                estimate.staging = Some(whole_row_staging(
                    &specs,
                    clamped_cube_rows(boxes, box_rows, specs.row_count),
                    specs.walked_value_count(planes.count * planes.width, boxes, lane_count),
                    specs.owner_run(planes.width, lane_count),
                    shared_memory as u64,
                ));
            },
        )
    }

    /// Prepares a hypercube-scope standalone reduction stage using last-arrival merge or direct
    /// atomic add according to [`HypercubeCompositionSettings::reduce_mode`] and `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] when `hw` lacks cube-meeting support (or required atomics),
    /// settings or `workspace` are declined, or the sink contract is violated.
    pub fn prepare_hypercube(
        hw: &Hardware,
        stage: &StagePlan,
        settings: &HypercubeCompositionSettings,
        workspace: WorkspacePolicy,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        if settings.unit_line_count == 0 {
            return Err(Decline::Unserved {
                why: ZERO_UNIT_LINES,
            });
        }
        let specs = ReduceSpecs::extract(stage)?;
        let item = specs.work_item();
        let mk_settings = CubeStagedReduceMicrokernelSettings {
            plane_count: settings.planes_per_cube_count as usize,
        };
        let use_atomic = match settings.reduce_mode {
            HypercubeReduceMode::Atomic => true,
            HypercubeReduceMode::LastArrival => false,
            HypercubeReduceMode::Auto => {
                specs.operation == ReduceOperation::Sum
                    && specs.writes == ReduceWrites::Values
                    && (workspace == WorkspacePolicy::Absent
                        || HypercubeArrivalGate::runs_on(hw).is_err())
            }
        };
        match use_atomic {
            true => prepare_hypercube_atomic_reduce(
                hw,
                stage,
                &specs,
                &item,
                &mk_settings,
                settings.unit_line_count,
                contract,
                include_estimate,
            ),
            false => prepare_hypercube_last_arrival_reduce(
                hw,
                stage,
                &specs,
                &item,
                &mk_settings,
                settings.unit_line_count,
                workspace,
                contract,
                include_estimate,
            ),
        }
    }

    /// Validates that `elem` is a numeric element (not bool or complex) supporting `usage` on `hw`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] with `non_numeric_why` or `usage_why` when declined.
    pub fn check_numeric_usage(
        hw: &Hardware,
        elem: ElemType,
        usage: TypeUsage,
        non_numeric_why: &'static str,
        usage_why: &'static str,
    ) -> Result<(), Decline> {
        if elem.is_bool() || elem.is_complex() {
            return Err(Decline::Unserved {
                why: non_numeric_why,
            });
        }
        if !hw.properties.features.type_usage(elem).contains(usage) {
            return Err(Decline::Unserved { why: usage_why });
        }
        Ok(())
    }

    /// Validates `workspace` against `layout`, returning `absent_why` or `short_why` on decline.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] when `workspace` is absent or too small for `layout`.
    pub fn check_workspace_policy(
        workspace: WorkspacePolicy,
        layout: &WorkspaceLayout,
        absent_why: &'static str,
        short_why: &'static str,
    ) -> Result<(), Decline> {
        match workspace {
            WorkspacePolicy::Absent => Err(Decline::Unserved { why: absent_why }),
            WorkspacePolicy::Unbounded => Ok(()),
            WorkspacePolicy::Bounded(budget) if budget.holds(layout) => Ok(()),
            WorkspacePolicy::Bounded(_) => Err(Decline::Unserved { why: short_why }),
        }
    }
}

fn plan_admission(hw: &Hardware, specs: &ReduceSpecs) -> Result<(), Decline> {
    if specs.has_tiled_operand {
        return Err(Decline::Unserved {
            why: TILED_OPERAND_UNSUPPORTED,
        });
    }
    check_numeric_usage(hw, specs.input_elem, TypeUsage::Buffer, NO_BUFFER_USAGE)?;
    check_numeric_usage(
        hw,
        specs.accum_elem,
        TypeUsage::Arithmetic,
        NO_ARITHMETIC_USAGE,
    )?;
    check_numeric_usage(hw, specs.out_elem, TypeUsage::Buffer, NO_BUFFER_USAGE)?;
    check_indices(hw, specs)?;
    check_mean_division(hw, specs)
}

fn check_numeric_usage(
    hw: &Hardware,
    elem: ElemType,
    usage: TypeUsage,
    why: &'static str,
) -> Result<(), Decline> {
    ReducePreparer::check_numeric_usage(hw, elem, usage, NON_NUMERIC_OPERAND, why)
}

fn check_indices(hw: &Hardware, specs: &ReduceSpecs) -> Result<(), Decline> {
    if !specs.carries_indices() {
        return match specs.indices {
            Some(_) => Err(Decline::Unserved {
                why: UNSUPPORTED_INDICES,
            }),
            None => Ok(()),
        };
    }
    if let Some((_, elem)) = specs.indices {
        check_numeric_usage(hw, elem, TypeUsage::Buffer, NO_BUFFER_USAGE)?;
    }
    check_numeric_usage(
        hw,
        ElemType::UInt(UIntKind::U32),
        TypeUsage::Arithmetic,
        NO_ARITHMETIC_USAGE,
    )?;
    if u32::try_from(specs.reduced_count).is_err() {
        return Err(Decline::Unserved {
            why: INDEXED_PAST_32_BITS,
        });
    }
    let last_index = specs.reduced_count.saturating_sub(1) as u128;
    let index_elem = ReduceMicrokernel::index_output_element(
        specs.operation.writes(),
        specs.out_elem,
        specs.indices.map(|(_, elem)| elem),
    );
    if let Some(elem) = index_elem
        && let Some(max_index) = ReduceMicrokernel::integer_max_value(elem)
        && last_index > max_index
    {
        return Err(Decline::Unserved {
            why: INDEX_OUTPUT_OVERFLOW,
        });
    }
    Ok(())
}

fn check_mean_division(hw: &Hardware, specs: &ReduceSpecs) -> Result<(), Decline> {
    if !specs.operation.divides_by_count() {
        return Ok(());
    }
    let acc = specs.accum_elem;
    if acc.size() < size_of::<f32>() {
        return check_numeric_usage(
            hw,
            ElemType::Float(FloatKind::F32),
            TypeUsage::Arithmetic,
            NO_ARITHMETIC_USAGE,
        );
    }
    if let Some(max_count) = ReduceMicrokernel::integer_max_value(acc)
        && (specs.reduced_count as u128) > max_count
    {
        return Err(Decline::Unserved {
            why: MEAN_DIVISOR_OVERFLOW,
        });
    }
    Ok(())
}

fn clamped_cube_rows(raw_boxes: usize, box_rows: usize, row_count: usize) -> usize {
    let row_boxes = row_count.div_ceil(box_rows);
    let cube_boxes = raw_boxes.min(row_boxes).max(1);
    (cube_boxes * box_rows).min(row_count).max(1)
}

fn clamped_run_elements(width: usize, lane_count: usize, line_extent: usize) -> usize {
    (width * lane_count).min(line_extent.max(1))
}

fn clamped_unit_cube(hw: &Hardware, target_units: u32) -> (u32, UnitCube) {
    let dispatch_plane = UnitCompositionSettings::clamped_dispatch_plane(hw);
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

/// The values of a row one cube reduces: each of the cube's units walks `unit_lines` lines, or
/// the fewer the row leaves it (rounded up to a power of two so short rows share compiled kernels).
fn hypercube_split_part(
    specs: &ReduceSpecs,
    row_lanes: usize,
    part_units: usize,
    unit_lines: usize,
) -> usize {
    let line_of_units = part_units.saturating_mul(row_lanes).max(1);
    let row_lines = specs.reduced_count.div_ceil(line_of_units);
    let walked_lines = row_lines
        .clamp(1, unit_lines)
        .next_power_of_two()
        .min(unit_lines);
    line_of_units.saturating_mul(walked_lines)
}

fn hypercube_split_partitioning(
    space: Space,
    box_rows: usize,
    part: usize,
    written_per_row_count: usize,
) -> Partitioning {
    StageExtractor::cube_partitioning(
        space,
        &[
            (BATCH, box_rows),
            (REDUCED, part),
            (SLOTS, written_per_row_count),
        ],
        &[REDUCED, BATCH],
    )
}

fn finalize_reduce_stage(
    hw: &Hardware,
    stage: &StagePlan,
    contract: Option<&SinkContract>,
    include_estimate: bool,
    launch: StageLaunch,
    node: MicrokernelNode,
    estimate_fn: impl FnOnce(&Grid, &mut KernelEstimate),
) -> Result<PreparedStage, Decline> {
    let mut dynamic = [BATCH; 8];
    let mut len = 0usize;
    for (slot, dim) in dynamic.iter_mut().zip(
        launch
            .partitioning
            .space()
            .dimensions()
            .filter(|&dim| dim != SLOTS),
    ) {
        *slot = dim;
        len += 1;
    }
    StageExtractor::new(stage).finalize_stage(
        hw,
        contract,
        include_estimate,
        launch,
        &dynamic[..len],
        node,
        estimate_fn,
    )
}

fn workspace_start_alignments(
    workspace: WorkspacePolicy,
    accum_elem: ElemType,
    carries_indices: bool,
) -> [Option<ElemAlignment>; 2] {
    let WorkspacePolicy::Bounded(budget) = workspace else {
        return [None, None];
    };
    [
        Some(ElemAlignment::at_start(
            budget.partials_start_bytes,
            accum_elem.size(),
        )),
        carries_indices
            .then(|| ElemAlignment::at_start(budget.partial_indices_start_bytes, size_of::<u32>())),
    ]
}

#[allow(clippy::too_many_arguments, reason = "internal preparation helper")]
fn prepare_hypercube_last_arrival_reduce(
    hw: &Hardware,
    stage: &StagePlan,
    specs: &ReduceSpecs,
    item: &ReduceWorkItem,
    mk_settings: &CubeStagedReduceMicrokernelSettings,
    unit_lines: usize,
    workspace: WorkspacePolicy,
    contract: Option<&SinkContract>,
    include_estimate: bool,
) -> Result<PreparedStage, Decline> {
    plan_admission(hw, specs)?;
    if u32::try_from(specs.reduced_count).is_err() {
        return Err(Decline::Unserved {
            why: ROW_PAST_32_BITS,
        });
    }
    StageExtractor::require_u32_atomic_counter(
        hw,
        Decline::Unserved {
            why: NO_U32_ATOMIC_COUNTER,
        },
    )?;
    HypercubeArrivalGate::runs_on(hw)?;
    let microkernel = HypercubeLastArrivalReduceMicrokernel::best(hw, item, mk_settings)?;
    let carries_indices = specs.carries_indices();
    let extra_elements = [
        Some(specs.accum_elem),
        carries_indices.then_some(ElemType::UInt(UIntKind::U32)),
    ];
    let extra_alignments = workspace_start_alignments(workspace, specs.accum_elem, carries_indices);
    let lane_count = resolve_lane_count(
        hw,
        specs,
        stage,
        &microkernel,
        extra_elements,
        extra_alignments,
    )?;
    let part_units = microkernel.part().units();
    let box_rows = specs.box_rows(lane_count);
    let row_lanes = item.row_lanes_at_lane_count(lane_count).max(1);
    let part = hypercube_split_part(specs, row_lanes, part_units, unit_lines);
    let part_count = specs.reduced_count.div_ceil(part).max(1);
    let partial_count = part_count
        .saturating_mul(specs.written_per_row_count)
        .saturating_mul(row_lanes);
    let space = Space::new(&[
        (BATCH, specs.row_count),
        (REDUCED, specs.reduced_count),
        (SLOTS, specs.written_per_row_count),
        (PARTIALS, partial_count),
    ]);
    let partitioning =
        hypercube_split_partitioning(space, box_rows, part, specs.written_per_row_count);
    let row_boxes = specs.row_count.div_ceil(box_rows);
    let value_count = specs.row_count.saturating_mul(partial_count);
    let index_count = if carries_indices { value_count } else { 0 };
    let layout = WorkspaceLayout {
        value_count,
        index_count,
        arrival_count: row_boxes,
        partials_bytes: value_count.saturating_mul(specs.accum_elem.size().max(1)),
        partial_indices_bytes: index_count.saturating_mul(size_of::<u32>()),
        arrivals_bytes: row_boxes.saturating_mul(size_of::<u32>()),
    };
    let shared_memory = microkernel.shared_memory_bytes_at_lane_count(lane_count);
    let prepared = finalize_reduce_stage(
        hw,
        stage,
        contract,
        include_estimate,
        StageLaunch {
            scope: Scope::Hypercube,
            partitioning,
            resources: CubeResources {
                plane_width: part_units as u32,
                shared_memory,
            },
            lane_count,
            output_element_count: specs.output_element_count(),
            out_elem_size_bytes: specs.out_elem.size().max(1),
            supports_sink: false,
            workspace_layout: Some(layout),
        },
        MicrokernelNode::Reduce(ReduceMicrokernel::HypercubeLastArrival(microkernel)),
        |grid, estimate| {
            let planes = grid.planes();
            microkernel.estimate(item, &(), planes, estimate);
            estimate.staging = Some(last_arrival_staging(
                specs,
                box_rows,
                part,
                row_lanes,
                lane_count,
                planes.width,
                shared_memory as u64,
            ));
        },
    )?;
    ReducePreparer::check_workspace_policy(
        workspace,
        &layout,
        WRITES_NO_PARTIALS,
        PARTIALS_TOO_SHORT,
    )?;
    Ok(prepared)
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
    plan_admission(hw, specs)?;
    if !hw
        .properties
        .atomic_type_usage(Type::atomic(specs.out_elem))
        .contains(AtomicUsage::Add)
    {
        return Err(Decline::Unserved { why: NO_ATOMIC_ADD });
    }
    let microkernel = HypercubeAtomicReduceMicrokernel::best(hw, item, mk_settings)?;
    let lane_count =
        resolve_lane_count(hw, specs, stage, &microkernel, [None, None], [None, None])?;
    let part_units = microkernel.part().units();
    let box_rows = specs.box_rows(lane_count);
    let row_lanes = item.row_lanes_at_lane_count(lane_count).max(1);
    let part = hypercube_split_part(specs, row_lanes, part_units, unit_lines);
    let partitioning =
        hypercube_split_partitioning(specs.space(), box_rows, part, specs.written_per_row_count);
    let shared_memory = microkernel
        .part()
        .shared_memory_bytes_at_lane_count(lane_count);
    finalize_reduce_stage(
        hw,
        stage,
        contract,
        include_estimate,
        StageLaunch {
            scope: Scope::Hypercube,
            partitioning,
            resources: CubeResources {
                plane_width: part_units as u32,
                shared_memory,
            },
            lane_count,
            output_element_count: specs.output_element_count(),
            out_elem_size_bytes: specs.out_elem.size().max(1),
            supports_sink: false,
            workspace_layout: None,
        },
        MicrokernelNode::Reduce(ReduceMicrokernel::HypercubeAtomic(microkernel)),
        |grid, estimate| {
            let planes = grid.planes();
            microkernel.estimate(item, &(), planes, estimate);
            estimate.staging = Some(atomic_staging(
                specs,
                box_rows,
                part,
                lane_count,
                planes.width,
                shared_memory as u64,
            ));
        },
    )
}

fn whole_row_staging(
    specs: &ReduceSpecs,
    cube_rows: usize,
    walked_values: usize,
    run: PlaneRun,
    shared_bytes: u64,
) -> CubeStaging {
    let input_elems = cube_rows * specs.reduced_count;
    let out_cells = cube_rows * specs.written_per_row_count;
    let input_size = specs.input_elem.size();
    let out_size = specs.out_elem.size();
    let out_run = run.out.min(out_cells).max(1);
    let mut writes = vec![GlobalStream::new(
        (out_cells * out_size) as u64,
        out_run * out_size,
    )];
    if let Some((_, indices_elem)) = specs.indices {
        writes.push(scaled_elem_stream(out_cells, out_run, indices_elem));
    }
    RowStorePreparer::cube_staging(
        walked_values as f64,
        vec![GlobalStream::new(
            (input_elems * input_size) as u64,
            run.input.clamp(1, input_elems.max(1)) * input_size,
        )],
        writes,
        shared_bytes,
        NO_DRAIN_ATOMICS,
    )
}

fn scaled_elem_stream(cells: usize, run: usize, elem: ElemType) -> GlobalStream {
    let size = elem.size();
    GlobalStream::new((cells * size) as u64, run * size)
}

/// The values one cube's units walk, those past the row's end included, and what the cube reads of
/// its part: only the row's own.
fn part_input_stream(
    specs: &ReduceSpecs,
    box_rows: usize,
    part: usize,
    lane_count: usize,
    planes_width: usize,
) -> (usize, GlobalStream) {
    let read_elems = box_rows * part.min(specs.reduced_count);
    let run_elements = clamped_run_elements(planes_width, lane_count, specs.line_extent);
    let stream = GlobalStream::new(
        (read_elems * specs.input_elem.size()) as u64,
        run_elements.max(1) * specs.input_elem.size(),
    );
    (box_rows * part, stream)
}

fn push_partial_index_streams(
    specs: &ReduceSpecs,
    partial_elems: usize,
    lane_count: usize,
    reads: &mut Vec<GlobalStream>,
    writes: &mut Vec<GlobalStream>,
) {
    if !specs.carries_indices() {
        return;
    }
    let idx_stream = GlobalStream::new(
        (partial_elems * size_of::<u32>()) as u64,
        lane_count.max(1) * size_of::<u32>(),
    );
    reads.push(idx_stream);
    writes.push(idx_stream);
}

fn push_output_index_stream(
    specs: &ReduceSpecs,
    out_cells: usize,
    part_count: usize,
    lane_count: usize,
    writes: &mut Vec<GlobalStream>,
) {
    let Some((_, indices_elem)) = specs.indices else {
        return;
    };
    let idx_size = indices_elem.size();
    writes.push(GlobalStream::new(
        ((out_cells * idx_size) / part_count).max(1) as u64,
        lane_count.max(1) * idx_size,
    ));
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
    let part_count = specs.reduced_count.div_ceil(part).max(1);
    let (walked_elems, input_stream) =
        part_input_stream(specs, box_rows, part, lane_count, planes_width);
    let partial_elems = box_rows * specs.written_per_row_count * row_lanes;
    let acc_size = specs.accum_elem.size();
    let mut reads = vec![
        input_stream,
        GlobalStream::new(
            (partial_elems * acc_size) as u64,
            lane_count.max(1) * acc_size,
        ),
    ];
    let mut writes = vec![GlobalStream::new(
        (partial_elems * acc_size) as u64,
        lane_count.max(1) * acc_size,
    )];
    push_partial_index_streams(specs, partial_elems, lane_count, &mut reads, &mut writes);
    let out_cells = box_rows * specs.written_per_row_count;
    writes.push(GlobalStream::new(
        ((out_cells * specs.out_elem.size()) / part_count).max(1) as u64,
        lane_count.max(1) * specs.out_elem.size(),
    ));
    push_output_index_stream(specs, out_cells, part_count, lane_count, &mut writes);
    RowStorePreparer::cube_staging(
        (walked_elems + partial_elems) as f64,
        reads,
        writes,
        shared_bytes,
        ONE_DRAIN_ATOMIC,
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
    let (walked_elems, input_stream) =
        part_input_stream(specs, box_rows, part, lane_count, planes_width);
    let out_cells = box_rows * specs.written_per_row_count;
    RowStorePreparer::cube_staging(
        walked_elems as f64,
        vec![input_stream],
        vec![GlobalStream::new(
            (out_cells * specs.out_elem.size()) as u64,
            lane_count.max(1) * specs.out_elem.size(),
        )],
        shared_bytes,
        out_cells as u64,
    )
}

fn resolve_lane_count<M: Microkernel<Operand = ReduceOperand, CubeSpace = ()>>(
    hw: &Hardware,
    specs: &ReduceSpecs,
    stage: &StagePlan,
    microkernel: &M,
    extra_elements: [Option<ElemType>; 2],
    extra_alignments: [Option<ElemAlignment>; 2],
) -> Result<usize, Decline> {
    let mut vectorization = Vectorization::new();
    microkernel.vectorize(&(), &mut vectorization);
    let extractor = StageExtractor::new(stage);
    let input_binding = extractor.apply_line_binding_alignment(
        &mut vectorization,
        ReduceOperand::Input,
        specs.input_id,
        specs.input_elem,
        specs.line_extent,
    );
    extractor.apply_optional_binding_alignment(
        &mut vectorization,
        ReduceOperand::Out,
        specs.out_id,
        specs.out_elem.size().max(1),
    );
    if let Some((indices_id, indices_elem)) = specs.indices {
        extractor.apply_optional_binding_alignment(
            &mut vectorization,
            ReduceOperand::Out,
            indices_id,
            indices_elem.size().max(1),
        );
    }
    for alignment in extra_alignments.into_iter().flatten() {
        vectorization.require(VectorRequirement::Aligned {
            operand: ReduceOperand::Input,
            alignment,
        });
    }
    let input_ceiling = extra_elements.into_iter().flatten().fold(
        specs.work_item().widest_line(hw).map_or_else(
            || hw.vector_ceiling(specs.input_elem),
            |cap| hw.vector_ceiling(specs.input_elem).min(cap),
        ),
        |ceiling, elem| ceiling.min(hw.vector_ceiling(elem)),
    );
    let out_ceiling = specs.indices.map_or_else(
        || hw.vector_ceiling(specs.out_elem),
        |(_, indices_elem)| {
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

fn extract_topk_k(
    space: &Space,
    input_dims: &[Dimension],
    out: &OperandSpec,
    reduce_dim: Dimension,
) -> Result<usize, Decline> {
    let k = out
        .dims
        .iter()
        .find(|&&d| d == reduce_dim || !input_dims.contains(&d))
        .map_or(1, |&d| space.extent(d));
    if k == 0 {
        return Err(Decline::Unserved { why: EMPTY_TOP_K });
    }
    Ok(k)
}

fn map_algebra(
    algebra: Algebra,
    with_indices: bool,
    space: &Space,
    input_dims: &[Dimension],
    out: &OperandSpec,
    reduce_dim: Dimension,
) -> Result<(ReduceOperation, ReduceWrites), Decline> {
    let op = match (algebra, with_indices) {
        (Algebra::Monoid(Monoid::Sum), false) => ReduceOperation::Sum,
        (Algebra::Monoid(Monoid::Prod), false) => ReduceOperation::Prod,
        (Algebra::Monoid(Monoid::Max), false) => ReduceOperation::Max,
        (Algebra::Monoid(Monoid::Min), false) => ReduceOperation::Min,
        (Algebra::MaxAbs, false) => ReduceOperation::MaxAbs,
        (Algebra::Or, false) => ReduceOperation::Any,
        (Algebra::And, false) => ReduceOperation::All,
        (Algebra::ArgMax | Algebra::Monoid(Monoid::Max), _) => ReduceOperation::ArgMax,
        (Algebra::ArgMin | Algebra::Monoid(Monoid::Min), _) => ReduceOperation::ArgMin,
        (Algebra::TopK, false) => ReduceOperation::TopK {
            k: extract_topk_k(space, input_dims, out, reduce_dim)?,
        },
        (Algebra::TopK | Algebra::ArgTopK, _) => ReduceOperation::ArgTopK {
            k: extract_topk_k(space, input_dims, out, reduce_dim)?,
        },
        (Algebra::FiniteMaxAbs | Algebra::OnlineSoftmax | Algebra::LinearRecurrence(_), _) => {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_ALGEBRA,
            });
        }
        (_, true) => {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_INDICES,
            });
        }
    };
    let writes = match with_indices {
        true => ReduceWrites::Both,
        false => op.writes(),
    };
    Ok((op, writes))
}

fn accumulator_for(operation: ReduceOperation, input: ElemType) -> ElemType {
    if !matches!(
        operation,
        ReduceOperation::Sum | ReduceOperation::Prod | ReduceOperation::Mean
    ) {
        return input;
    }
    match input {
        ElemType::Float(FloatKind::F64)
        | ElemType::Int(IntKind::I64)
        | ElemType::UInt(UIntKind::U64)
        | ElemType::Index => input,
        ElemType::Float(_) => ElemType::Float(FloatKind::F32),
        ElemType::Int(_) => ElemType::Int(IntKind::I32),
        ElemType::UInt(_) => ElemType::UInt(UIntKind::U32),
        _ => input,
    }
}

#[cfg(test)]
mod tests {
    use cubecl::ir::{ElemType, FloatKind, UIntKind};
    use cubecl::tile::{Dimension, Monoid, Space};
    use cubek_microkernel::reduce::ReduceOperation;
    use cubek_std::algebra::Algebra;
    use cubek_std::devices;
    use cubek_std::operand::OperandBindingSpec;

    use crate::plan::ExecutionPlan;
    use crate::planning::{MicrokernelNode, ReduceMicrokernel};
    use crate::prepare::StagePreparer;
    use crate::prepare::workspace::WorkspacePolicy;
    use crate::problem::{MapOp, ProblemComposition};
    use crate::settings::{
        CubeCompositionSettings, HypercubeCompositionSettings, HypercubeReduceMode,
        PlaneCompositionSettings, ScopeSettings, UnitCompositionSettings,
    };

    const F32: ElemType = ElemType::Float(FloatKind::F32);
    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const U32: ElemType = ElemType::UInt(UIntKind::U32);
    const R: Dimension = Dimension(0);
    const K: Dimension = Dimension(1);
    const S: Dimension = Dimension(2);

    fn sum_stage(hw: &cubek_std::Hardware, rows: usize, cols: usize) -> crate::planning::StagePlan {
        let mut pc = ProblemComposition::new(Space::new(&[(R, rows), (K, cols)]));
        let input = pc.input(&[R, K]);
        let out = pc.reduce(input, Monoid::Sum, &[K]);
        pc.output(out).dynamic(&[R, K]);
        let bindings = [
            OperandBindingSpec::plain(input, F32),
            OperandBindingSpec::plain(out, F32),
        ];
        ExecutionPlan::plan(hw, pc, &bindings)
            .expect("compiles")
            .stages()[0]
            .clone()
    }

    #[test]
    fn sum_prepares_across_all_four_scopes_and_ignores_dynamic_extents() {
        let hw = devices::h100();
        let stage_a = sum_stage(&hw, 4, 256);
        let stage_b = sum_stage(&hw, 32, 1024);

        let preparer = StagePreparer::new();
        let unit_default = ScopeSettings::Unit(UnitCompositionSettings::DEFAULT);
        let u_a = preparer
            .prepare(
                &hw,
                &stage_a,
                &unit_default,
                WorkspacePolicy::Absent,
                None,
                true,
            )
            .expect("unit");
        let u_b = preparer
            .prepare(
                &hw,
                &stage_b,
                &unit_default,
                WorkspacePolicy::Absent,
                None,
                true,
            )
            .expect("unit");
        assert!(matches!(
            u_a.blueprint.node_at(0),
            Some(MicrokernelNode::Reduce(ReduceMicrokernel::UnitDirect(_)))
        ));
        assert_eq!(u_a.blueprint, u_b.blueprint);

        let p_a = preparer
            .prepare(
                &hw,
                &stage_a,
                &ScopeSettings::Plane(PlaneCompositionSettings::DEFAULT),
                WorkspacePolicy::Absent,
                None,
                true,
            )
            .expect("plane");
        assert!(matches!(
            p_a.blueprint.node_at(0),
            Some(MicrokernelNode::Reduce(ReduceMicrokernel::PlaneShuffle(_)))
        ));

        let c_a = preparer
            .prepare(
                &hw,
                &stage_a,
                &ScopeSettings::Cube(CubeCompositionSettings::DEFAULT),
                WorkspacePolicy::Absent,
                None,
                true,
            )
            .expect("cube");
        assert!(matches!(
            c_a.blueprint.node_at(0),
            Some(MicrokernelNode::Reduce(ReduceMicrokernel::CubeStaged(_)))
        ));

        let hc_settings = ScopeSettings::Hypercube(HypercubeCompositionSettings {
            reduce_mode: HypercubeReduceMode::LastArrival,
            ..HypercubeCompositionSettings::DEFAULT
        });
        let hc_a = preparer
            .prepare(
                &hw,
                &stage_a,
                &hc_settings,
                WorkspacePolicy::Unbounded,
                None,
                true,
            )
            .expect("hypercube last arrival");
        assert!(matches!(
            hc_a.blueprint.node_at(0),
            Some(MicrokernelNode::Reduce(
                ReduceMicrokernel::HypercubeLastArrival(_)
            ))
        ));
        assert!(hc_a.workspace_layout.is_some());
    }

    #[test]
    fn mean_via_div_extent_and_topk_accumulator_override_extract_correctly() {
        let hw = devices::h100();
        let mut mean_pc = ProblemComposition::new(Space::new(&[(R, 4), (K, 128)]));
        let x = mean_pc.input(&[R, K]);
        let sum = mean_pc.reduce(x, Monoid::Sum, &[K]);
        let mean = mean_pc.map(MapOp::DivExtent { dim: K }, &[sum]);
        mean_pc.output(mean).dynamic(&[R, K]);
        let mean_stage = ExecutionPlan::plan(
            &hw,
            mean_pc,
            &[
                OperandBindingSpec::plain(x, F16),
                OperandBindingSpec::plain(mean, F16),
            ],
        )
        .expect("mean compiles")
        .stages()[0]
            .clone();
        let specs = super::ReduceSpecs::extract(&mean_stage).expect("mean extracts");
        assert_eq!(specs.operation, ReduceOperation::Mean);
        assert_eq!(specs.accum_elem, F32);

        let mut topk_pc = ProblemComposition::new(Space::new(&[(R, 4), (K, 128), (S, 20)]));
        let inp = topk_pc.input(&[R, K]);
        let (vals, idx) = topk_pc.reduce_indexed(inp, Algebra::TopK, &[K], &[R, S], None);
        topk_pc.output(vals).output(idx).dynamic(&[R, K]);
        let topk_stage = ExecutionPlan::plan(
            &hw,
            topk_pc,
            &[
                OperandBindingSpec::plain(inp, F16),
                OperandBindingSpec::plain(vals, F16).with_accumulator_elem(F32),
                OperandBindingSpec::plain(idx, U32),
            ],
        )
        .expect("topk compiles")
        .stages()[0]
            .clone();
        let topk_specs = super::ReduceSpecs::extract(&topk_stage).expect("topk extracts");
        assert_eq!(topk_specs.operation, ReduceOperation::ArgTopK { k: 20 });
        assert_eq!(topk_specs.accum_elem, F32);
    }

    #[test]
    fn declines_tiled_operands_and_absent_workspace_for_last_arrival() {
        let hw = devices::h100();
        let mut pc = ProblemComposition::new(Space::new(&[(R, 4), (K, 256)]));
        let x = pc.input(&[R, K]);
        let out = pc.reduce(x, Monoid::Sum, &[K]);
        pc.output(out);
        let tiled_stage = ExecutionPlan::plan(
            &hw,
            pc,
            &[
                OperandBindingSpec::plain(x, F32).with_tiled(true),
                OperandBindingSpec::plain(out, F32),
            ],
        )
        .expect("compiles")
        .stages()[0]
            .clone();
        let preparer = StagePreparer::new();
        assert_eq!(
            preparer
                .prepare(
                    &hw,
                    &tiled_stage,
                    &ScopeSettings::Unit(UnitCompositionSettings::DEFAULT),
                    WorkspacePolicy::Absent,
                    None,
                    false,
                )
                .err(),
            Some(cubecl::tile::launch::Decline::Unserved {
                why: super::TILED_OPERAND_UNSUPPORTED,
            })
        );

        let stage = sum_stage(&hw, 4, 256);
        let hc_settings = ScopeSettings::Hypercube(HypercubeCompositionSettings {
            reduce_mode: HypercubeReduceMode::LastArrival,
            ..HypercubeCompositionSettings::DEFAULT
        });
        assert_eq!(
            preparer
                .prepare(
                    &hw,
                    &stage,
                    &hc_settings,
                    WorkspacePolicy::Absent,
                    None,
                    false,
                )
                .err(),
            Some(cubecl::tile::launch::Decline::Unserved {
                why: super::WRITES_NO_PARTIALS,
            })
        );
    }

    #[test]
    fn sum_div_arbitrary_scalar_and_extra_exported_output_decline_unserved() {
        let hw = devices::h100();
        let mut pc = ProblemComposition::new(Space::new(&[(R, 4), (K, 128)]));
        let x = pc.input(&[R, K]);
        let scale = pc.scalar();
        let sum = pc.reduce(x, Monoid::Sum, &[K]);
        let scaled = pc.map(MapOp::Div, &[sum, scale]);
        pc.output(scaled);
        let stage = ExecutionPlan::plan(
            &hw,
            pc,
            &[
                OperandBindingSpec::plain(x, F32),
                OperandBindingSpec::plain(scale, F32),
                OperandBindingSpec::plain(scaled, F32),
            ],
        )
        .expect("compiles")
        .stages()[0]
            .clone();
        assert!(!super::ReduceSpecs::is_standalone(&stage));
        let err = super::ReduceSpecs::extract(&stage)
            .expect_err("sum / arbitrary_scalar must not extract as Mean");
        assert!(!err.is_broken());

        let mut extra_pc = ProblemComposition::new(Space::new(&[(R, 4), (K, 128)]));
        let ex = extra_pc.input(&[R, K]);
        let esum = extra_pc.reduce(ex, Monoid::Sum, &[K]);
        let emean = extra_pc.map(MapOp::DivExtent { dim: K }, &[esum]);
        extra_pc.output(esum).output(emean);
        let extra_stage = ExecutionPlan::plan(
            &hw,
            extra_pc,
            &[
                OperandBindingSpec::plain(ex, F32),
                OperandBindingSpec::plain(esum, F32),
                OperandBindingSpec::plain(emean, F32),
            ],
        )
        .expect("compiles")
        .stages()[0]
            .clone();
        assert!(!super::ReduceSpecs::is_standalone(&extra_stage));
        let extra_err = super::ReduceSpecs::extract(&extra_stage)
            .expect_err("mean with extra exported intermediate sum must decline");
        assert!(!extra_err.is_broken());

        let mut partial_pc = ProblemComposition::new(Space::new(&[(R, 4), (K, 128), (S, 4)]));
        let px = partial_pc.input(&[R, K]);
        let (pvals, _pidx) = partial_pc.reduce_indexed(px, Algebra::TopK, &[K], &[R, S], None);
        partial_pc.output(pvals);
        let partial_stage = ExecutionPlan::plan(
            &hw,
            partial_pc,
            &[
                OperandBindingSpec::plain(px, F32),
                OperandBindingSpec::plain(pvals, F32),
            ],
        )
        .expect("compiles")
        .stages()[0]
            .clone();
        let partial_err = super::ReduceSpecs::extract(&partial_stage).expect_err(
            "single reduce whose exported outputs differ from node outputs must decline",
        );
        assert!(!partial_err.is_broken());
    }
}
