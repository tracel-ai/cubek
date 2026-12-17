//! Shared pure extraction and preparation helpers for standalone reduction composition stages.

use cubecl::ir::{ElemType, FloatKind, IntKind, Type, UIntKind, features::AtomicUsage};
use cubecl::tile::launch::{Decline, VectorRequirement, Vectorization};
use cubecl::tile::layout::ElemAlignment;
use cubecl::tile::space::{CubeOrder, PlaneOrder, UnitCube};
use cubecl::tile::{Dimension, Levels, Partitioning, Space};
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
use cubek_std::Hardware;
use cubek_std::algebra::Algebra;
use cubek_std::microkernel::{KernelEstimate, Microkernel};
use cubek_std::routine::{CubeResources, Grid};
use cubek_std::scope::Scope;
use cubek_std::sink::SinkContract;

use crate::blueprint::CompositionBlueprint;
use crate::compile::StagePlan;
use crate::prepare::contraction::total_workspace_bytes;
use crate::prepare::preparer::PreparedStage;
use crate::prepare::row_ops::validate_row_sink;
use crate::problem::ElementaryProblem;
use crate::settings::{
    CubeCompositionSettings, HypercubeCompositionSettings, PlaneCompositionSettings,
    UnitCompositionSettings,
};

const UNSUPPORTED_REDUCE: &str = "stage does not match a standalone single-axis reduction";
const UNSUPPORTED_ALGEBRA: &str = "reduction algebra is not served by the reduce microkernels";
const UNSUPPORTED_INDICES: &str =
    "two-output reduction with indices is supported only for Max, Min, ArgMax, ArgMin, and TopK";
const INVALID_RUNTIME_K: &str = "top-k runtime_k_input must reference a scalar integer operand";
const EMPTY_TOP_K: &str = "top-k reduction requires a slot extent of at least one";
const EMPTY_REDUCE_EXTENT: &str = "reduction requires a non-empty reduced dimension";
const ZERO_UNITS: &str = "unit reduction requires at least one unit per cube";
const ZERO_PLANES: &str = "plane reduction requires at least one plane per cube";
const ZERO_SPLIT_COUNT: &str = "hypercube reduction split_count must be at least one";
const NO_ATOMIC_ADD: &str = "the device has no atomic add for the output element";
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
    /// Reduction operation executed by the microkernel.
    pub operation: ReduceOperation,
    /// Whether values, indices, or both are written.
    pub writes: ReduceWrites,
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

    /// Returns the owner box for a single line of rows at `lane_count`.
    pub fn owner_box(&self, lane_count: usize) -> [(Dimension, usize); 2] {
        let box_rows = match self.reduced_is_innermost {
            true => 1,
            false => lane_count,
        };
        [(BATCH, box_rows), (SLOTS, self.written_per_row_count)]
    }
}

/// Structurally extracts a standalone single-axis reduction specification from `stage`.
///
/// # Errors
///
/// Returns [`Decline::Unserved`] if `stage` is not a single [`ElementaryProblem::Reduce`] node
/// with a supported [`Algebra`], output arity (1, or 2 for value+index reductions), and valid
/// optional `runtime_k_input` scalar operand.
pub fn extract_reduce(stage: &StagePlan) -> Result<ReduceSpecs, Decline> {
    let [node] = stage.problem.nodes.as_slice() else {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_REDUCE,
        });
    };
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
    let input = find_operand(stage, input_id)?;
    let has_runtime_k = if let Some(k_id) = runtime_k_input {
        let k_spec = find_operand(stage, *k_id)?;
        let is_int = matches!(
            k_spec.storage_elem,
            ElemType::UInt(_) | ElemType::Int(_) | ElemType::Index
        );
        if !k_spec.is_scalar || !is_int {
            return Err(Decline::Unserved {
                why: INVALID_RUNTIME_K,
            });
        }
        true
    } else {
        false
    };

    let (out, indices_elem) = match node.outputs.as_slice() {
        [out_id] => (find_operand(stage, *out_id)?, None),
        [val_id, idx_id] => {
            let val = find_operand(stage, *val_id)?;
            let idx = find_operand(stage, *idx_id)?;
            (val, Some(idx.storage_elem))
        }
        _ => {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_REDUCE,
            });
        }
    };

    let space = &stage.problem.space;
    let reduced_count = space.extent(*reduce_dim);
    if reduced_count == 0 {
        return Err(Decline::Unserved {
            why: EMPTY_REDUCE_EXTENT,
        });
    }
    let row_count = input
        .dims
        .iter()
        .filter(|&&d| d != *reduce_dim)
        .fold(1usize, |acc, &d| acc.saturating_mul(space.extent(d)));
    let reduced_is_innermost = input.dims.last().copied() == Some(*reduce_dim);
    let with_indices = indices_elem.is_some();

    let (operation, writes) = map_algebra(*algebra, with_indices, space, out, *reduce_dim)?;
    let accum_elem = accumulator_for(operation, input.storage_elem);

    Ok(ReduceSpecs {
        row_count,
        reduced_count,
        written_per_row_count: operation.written_per_row(),
        operation,
        writes,
        input_elem: input.storage_elem,
        accum_elem,
        out_elem: out.storage_elem,
        indices_elem,
        reduced_is_innermost,
        has_runtime_k,
    })
}

/// Returns whether `stage` is a single standalone reduction node.
pub fn is_standalone_reduce(stage: &StagePlan) -> bool {
    matches!(
        stage.problem.nodes.as_slice(),
        [node] if matches!(node.problem, ElementaryProblem::Reduce { .. })
    )
}

/// Prepares a unit-scope standalone reduction stage.
///
/// # Errors
///
/// Returns [`Decline::Unserved`] when settings, operand extraction, or the sink contract are
/// declined on `hw`.
pub fn prepare_unit_reduce(
    hw: &Hardware,
    stage: &StagePlan,
    settings: &UnitCompositionSettings,
    contract: Option<&SinkContract>,
) -> Result<PreparedStage, Decline> {
    if settings.units_per_cube_count == 0 {
        return Err(Decline::Unserved { why: ZERO_UNITS });
    }
    let specs = extract_reduce(stage)?;
    let item = specs.work_item();
    let microkernel =
        UnitDirectReduceMicrokernel::best(hw, &item, &UnitDirectReduceMicrokernelSettings)?;
    let lane_count = resolve_lane_count(hw, &specs, stage, &microkernel);
    let dispatch_plane = hw.dispatch_plane_size().max(1);
    let plane_width = settings.units_per_cube_count.min(dispatch_plane).max(1);
    let planes = (settings.units_per_cube_count / plane_width).max(1) as usize;
    let levels = Levels::leaf(&specs.owner_box(lane_count))
        .launch_units(
            &[BATCH],
            UnitCube {
                plane_unit_count: plane_width as usize,
                plane_count: planes,
            },
        )
        .build();
    let partitioning = Partitioning::new(specs.space(), levels);
    let grid = Grid::new(
        hw,
        &partitioning,
        CubeResources {
            plane_width,
            shared_memory: 0,
        },
    )?;
    let output_shape = validate_row_sink(
        hw,
        &grid,
        Scope::Unit,
        lane_count,
        specs.output_element_count(),
        specs.out_elem.size().max(1),
        false,
        contract,
    )?;
    let mut estimate = KernelEstimate::from(&grid);
    microkernel.estimate(&item, &(), grid.planes(), &mut estimate);
    let blueprint = CompositionBlueprint::for_unit_reduce(
        dynamic_reduce_partitioning(&partitioning),
        microkernel,
    );
    Ok(PreparedStage {
        blueprint,
        grid,
        output_shape,
        workspace_bytes: total_workspace_bytes(&stage.scratch),
        estimate: Some(estimate),
    })
}

/// Prepares a plane-scope standalone reduction stage.
///
/// # Errors
///
/// Returns [`Decline::Unserved`] when settings, plane features, or the sink contract are declined
/// on `hw`.
pub fn prepare_plane_reduce(
    hw: &Hardware,
    stage: &StagePlan,
    settings: &PlaneCompositionSettings,
    contract: Option<&SinkContract>,
) -> Result<PreparedStage, Decline> {
    if settings.planes_per_cube_count == 0 {
        return Err(Decline::Unserved { why: ZERO_PLANES });
    }
    let specs = extract_reduce(stage)?;
    let item = specs.work_item();
    let microkernel =
        PlaneShuffleReduceMicrokernel::best(hw, &item, &PlaneShuffleReduceMicrokernelSettings)?;
    let lane_count = resolve_lane_count(hw, &specs, stage, &microkernel);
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
    let partitioning = Partitioning::new(specs.space(), levels);
    let grid = Grid::new(
        hw,
        &partitioning,
        CubeResources {
            plane_width: microkernel.lanes() as u32,
            shared_memory: 0,
        },
    )?;
    let output_shape = validate_row_sink(
        hw,
        &grid,
        Scope::Plane,
        lane_count,
        specs.output_element_count(),
        specs.out_elem.size().max(1),
        false,
        contract,
    )?;
    let mut estimate = KernelEstimate::from(&grid);
    microkernel.estimate(&item, &(), grid.planes(), &mut estimate);
    let blueprint = CompositionBlueprint::for_plane_shuffle_reduce(
        dynamic_reduce_partitioning(&partitioning),
        microkernel,
    );
    Ok(PreparedStage {
        blueprint,
        grid,
        output_shape,
        workspace_bytes: total_workspace_bytes(&stage.scratch),
        estimate: Some(estimate),
    })
}

/// Prepares a cube-scope standalone reduction stage.
///
/// # Errors
///
/// Returns [`Decline::Unserved`] when settings, plane features, shared memory, or the sink
/// contract are declined on `hw`.
pub fn prepare_cube_reduce(
    hw: &Hardware,
    stage: &StagePlan,
    settings: &CubeCompositionSettings,
    contract: Option<&SinkContract>,
) -> Result<PreparedStage, Decline> {
    if settings.planes_per_cube_count == 0 {
        return Err(Decline::Unserved { why: ZERO_PLANES });
    }
    let specs = extract_reduce(stage)?;
    let item = specs.work_item();
    let mk_settings = CubeStagedReduceMicrokernel::settings(hw)
        .into_iter()
        .find(|s| s.plane_count == settings.planes_per_cube_count as usize)
        .unwrap_or(CubeStagedReduceMicrokernelSettings {
            plane_count: settings.planes_per_cube_count as usize,
        });
    let microkernel = CubeStagedReduceMicrokernel::best(hw, &item, &mk_settings)?;
    let lane_count = resolve_lane_count(hw, &specs, stage, &microkernel);
    let microkernel = microkernel.across_rows(hw, lane_count, specs.row_count);
    let levels = microkernel
        .levels(&specs.owner_box(lane_count))
        .cubes(&[BATCH])
        .build();
    let partitioning = Partitioning::new(specs.space(), levels);
    let grid = Grid::new(
        hw,
        &partitioning,
        CubeResources {
            plane_width: microkernel.launch_plane_width() as u32,
            shared_memory: microkernel.shared_memory_bytes_at_lane_count(lane_count),
        },
    )?;
    let output_shape = validate_row_sink(
        hw,
        &grid,
        Scope::Cube,
        lane_count,
        specs.output_element_count(),
        specs.out_elem.size().max(1),
        false,
        contract,
    )?;
    let mut estimate = KernelEstimate::from(&grid);
    microkernel.estimate(&item, &(), grid.planes(), &mut estimate);
    let blueprint = CompositionBlueprint::for_cube_staged_reduce(
        dynamic_reduce_partitioning(&partitioning),
        microkernel,
    );
    Ok(PreparedStage {
        blueprint,
        grid,
        output_shape,
        workspace_bytes: total_workspace_bytes(&stage.scratch),
        estimate: Some(estimate),
    })
}

/// Prepares a hypercube-scope standalone reduction stage using last-arrival merge (or atomic add
/// when `use_atomic` is selected and supported).
///
/// # Errors
///
/// Returns [`Decline::Unserved`] when `hw` lacks cube-meeting support (or required atomics),
/// settings are invalid, or the sink contract is violated.
pub fn prepare_hypercube_reduce(
    hw: &Hardware,
    stage: &StagePlan,
    settings: &HypercubeCompositionSettings,
    contract: Option<&SinkContract>,
) -> Result<PreparedStage, Decline> {
    if settings.split_count == 0 {
        return Err(Decline::Unserved {
            why: ZERO_SPLIT_COUNT,
        });
    }
    let specs = extract_reduce(stage)?;
    let item = specs.work_item();
    if specs.operation == ReduceOperation::Sum
        && specs.writes == ReduceWrites::Values
        && HypercubeArrivalGate::runs_on(hw).is_err()
    {
        return prepare_hypercube_atomic_reduce(hw, stage, &specs, &item, contract);
    }
    HypercubeArrivalGate::runs_on(hw)?;
    let mk_settings = HypercubeLastArrivalReduceMicrokernel::settings(hw)
        .into_iter()
        .next()
        .unwrap_or(CubeStagedReduceMicrokernelSettings { plane_count: 4 });
    let microkernel = HypercubeLastArrivalReduceMicrokernel::best(hw, &item, &mk_settings)?;
    let lane_count = resolve_lane_count(hw, &specs, stage, &microkernel);
    let row_lanes = item.row_lanes_at_lane_count(lane_count).max(1);
    let part = microkernel
        .part()
        .units()
        .saturating_mul(DEFAULT_UNIT_LINES)
        .saturating_mul(row_lanes)
        .max(1);
    let box_rows = match specs.reduced_is_innermost {
        true => 1,
        false => lane_count,
    };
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
    let levels = Levels::leaf(&[
        (BATCH, box_rows),
        (REDUCED, part),
        (SLOTS, specs.written_per_row_count),
    ])
    .cubes(&[REDUCED, BATCH])
    .build();
    let partitioning = Partitioning::new(space, levels);
    let grid = Grid::new(
        hw,
        &partitioning,
        CubeResources {
            plane_width: microkernel.part().units() as u32,
            shared_memory: microkernel.shared_memory_bytes_at_lane_count(lane_count),
        },
    )?;
    let output_shape = validate_row_sink(
        hw,
        &grid,
        Scope::Hypercube,
        lane_count,
        specs.output_element_count(),
        specs.out_elem.size().max(1),
        false,
        contract,
    )?;
    let row_boxes = specs.row_count.div_ceil(box_rows);
    let partials_bytes = row_boxes
        .saturating_mul(partial_count)
        .saturating_mul(specs.accum_elem.size().max(1));
    let partial_indices_bytes = match specs.operation.carrier().carries_indices() {
        true => row_boxes
            .saturating_mul(partial_count)
            .saturating_mul(size_of::<u32>()),
        false => 0,
    };
    let workspace_bytes = total_workspace_bytes(&stage.scratch)
        .saturating_add(partials_bytes)
        .saturating_add(partial_indices_bytes);
    let mut estimate = KernelEstimate::from(&grid);
    microkernel.estimate(&item, &(), grid.planes(), &mut estimate);
    let blueprint = CompositionBlueprint::for_hypercube_last_arrival_reduce(
        dynamic_reduce_partitioning(&partitioning),
        microkernel,
    );
    Ok(PreparedStage {
        blueprint,
        grid,
        output_shape,
        workspace_bytes,
        estimate: Some(estimate),
    })
}

fn prepare_hypercube_atomic_reduce(
    hw: &Hardware,
    stage: &StagePlan,
    specs: &ReduceSpecs,
    item: &ReduceWorkItem,
    contract: Option<&SinkContract>,
) -> Result<PreparedStage, Decline> {
    if !hw
        .properties
        .atomic_type_usage(Type::atomic(specs.out_elem))
        .contains(AtomicUsage::Add)
    {
        return Err(Decline::Unserved { why: NO_ATOMIC_ADD });
    }
    HypercubeAtomicReduceMicrokernel::admits(item)?;
    let mk_settings = HypercubeAtomicReduceMicrokernel::settings(hw)
        .into_iter()
        .next()
        .unwrap_or(CubeStagedReduceMicrokernelSettings { plane_count: 4 });
    let microkernel = HypercubeAtomicReduceMicrokernel::best(hw, item, &mk_settings)?;
    let lane_count = resolve_lane_count(hw, specs, stage, &microkernel);
    let row_lanes = item.row_lanes_at_lane_count(lane_count).max(1);
    let part = microkernel
        .part()
        .units()
        .saturating_mul(DEFAULT_UNIT_LINES)
        .saturating_mul(row_lanes)
        .max(1);
    let box_rows = match specs.reduced_is_innermost {
        true => 1,
        false => lane_count,
    };
    let levels = Levels::leaf(&[
        (BATCH, box_rows),
        (REDUCED, part),
        (SLOTS, specs.written_per_row_count),
    ])
    .cubes(&[REDUCED, BATCH])
    .build();
    let partitioning = Partitioning::new(specs.space(), levels);
    let grid = Grid::new(
        hw,
        &partitioning,
        CubeResources {
            plane_width: microkernel.part().units() as u32,
            shared_memory: microkernel
                .part()
                .shared_memory_bytes_at_lane_count(lane_count),
        },
    )?;
    let output_shape = validate_row_sink(
        hw,
        &grid,
        Scope::Hypercube,
        lane_count,
        specs.output_element_count(),
        specs.out_elem.size().max(1),
        false,
        contract,
    )?;
    let mut estimate = KernelEstimate::from(&grid);
    microkernel.estimate(item, &(), grid.planes(), &mut estimate);
    let blueprint = CompositionBlueprint::for_hypercube_atomic_reduce(
        dynamic_reduce_partitioning(&partitioning),
        microkernel,
    );
    Ok(PreparedStage {
        blueprint,
        grid,
        output_shape,
        workspace_bytes: total_workspace_bytes(&stage.scratch),
        estimate: Some(estimate),
    })
}

fn dynamic_reduce_partitioning(partitioning: &Partitioning) -> Partitioning {
    let space = partitioning.space();
    let dynamic: Vec<Dimension> = space.dimensions().filter(|&d| d != SLOTS).collect();
    Partitioning::new(
        space.clone().with_dynamic(&dynamic),
        partitioning.levels().to_vec(),
    )
}

fn resolve_lane_count<M: Microkernel<Operand = ReduceOperand, CubeSpace = ()>>(
    hw: &Hardware,
    specs: &ReduceSpecs,
    stage: &StagePlan,
    microkernel: &M,
) -> usize {
    let mut vectorization = Vectorization::new();
    microkernel.vectorize(&(), &mut vectorization);
    let elem_bytes = specs.input_elem.size().max(1);
    let line_extent = match specs.reduced_is_innermost {
        true => specs.reduced_count,
        false => specs.row_count,
    };
    vectorization.require(VectorRequirement::Aligned {
        operand: ReduceOperand::Input,
        alignment: ElemAlignment::dense_rows(line_extent.max(1)),
    });
    for binding in stage.bindings.iter().filter(|b| b.alignment_bytes > 0) {
        let elems = (binding.alignment_bytes as usize) / elem_bytes;
        vectorization.require(VectorRequirement::Aligned {
            operand: ReduceOperand::Input,
            alignment: ElemAlignment::dense_rows(elems.max(1)),
        });
    }
    let ceiling = specs.work_item().widest_line(hw).map_or_else(
        || hw.vector_ceiling(specs.input_elem),
        |cap| hw.vector_ceiling(specs.input_elem).min(cap),
    );
    vectorization
        .width(ReduceOperand::Input, |_| ceiling)
        .max(1)
}

fn find_operand(
    stage: &StagePlan,
    id: cubek_std::operand::TensorId,
) -> Result<&cubek_std::operand::OperandSpec, Decline> {
    stage
        .problem
        .operands
        .iter()
        .find(|spec| spec.id == id)
        .ok_or(Decline::Unserved {
            why: UNSUPPORTED_REDUCE,
        })
}

fn map_algebra(
    algebra: Algebra,
    with_indices: bool,
    space: &Space,
    out: &cubek_std::operand::OperandSpec,
    reduce_dim: Dimension,
) -> Result<(ReduceOperation, ReduceWrites), Decline> {
    let op = match algebra {
        Algebra::Add => ReduceOperation::Sum,
        Algebra::Mul => ReduceOperation::Prod,
        Algebra::Max => match with_indices {
            true => ReduceOperation::ArgMax,
            false => ReduceOperation::Max,
        },
        Algebra::Min => match with_indices {
            true => ReduceOperation::ArgMin,
            false => ReduceOperation::Min,
        },
        Algebra::MaxAbs => ReduceOperation::MaxAbs,
        Algebra::Or => ReduceOperation::Any,
        Algebra::And => ReduceOperation::All,
        Algebra::ArgMax => ReduceOperation::ArgMax,
        Algebra::ArgMin => ReduceOperation::ArgMin,
        Algebra::TopK => {
            let k = out
                .dims
                .last()
                .filter(|&&d| d == reduce_dim || space.extent(d) > 0)
                .map_or(1, |&d| space.extent(d));
            if k == 0 {
                return Err(Decline::Unserved { why: EMPTY_TOP_K });
            }
            match with_indices {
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
            Algebra::Max | Algebra::Min | Algebra::ArgMax | Algebra::ArgMin | Algebra::TopK => {
                ReduceWrites::Both
            }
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
    use cubecl::quant::scheme::{QuantScheme, QuantStore, QuantValue};
    use cubecl::tile::{Dimension, Space};
    use cubek_microkernel::arrival::HypercubeArrivalGate;
    use cubek_microkernel::reduce::{ReduceOperation, ReduceWrites};
    use cubek_std::algebra::Algebra;
    use cubek_std::devices;
    use cubek_std::layout::ColumnRoles;
    use cubek_std::operand::{NodeId, OperandSpec, ProjectionKind, TensorId};
    use cubek_std::sink::SinkContract;

    use crate::compile::Pattern;
    use crate::plan::ExecutionPlan;
    use crate::prepare::cube::CubeLaunchPreparer;
    use crate::prepare::hypercube::HypercubeLaunchPreparer;
    use crate::prepare::plane::PlaneLaunchPreparer;
    use crate::prepare::preparer::LaunchPreparer;
    use crate::prepare::unit::UnitLaunchPreparer;
    use crate::problem::{ElementaryProblem, ProblemComposition, ProblemNode};
    use crate::settings::{
        CubeCompositionSettings, HypercubeCompositionSettings, PlaneCompositionSettings,
        ScopeSettings, UnitCompositionSettings,
    };

    use super::{INVALID_RUNTIME_K, UNSUPPORTED_INDICES, extract_reduce};

    const F32: ElemType = ElemType::Float(FloatKind::F32);
    const U32: ElemType = ElemType::UInt(UIntKind::U32);
    const R: Dimension = Dimension(0);
    const K: Dimension = Dimension(1);
    const S: Dimension = Dimension(2);

    fn tensor(id: u16, dims: &[Dimension], elem: ElemType) -> OperandSpec {
        OperandSpec {
            id: TensorId::new(id),
            scheme: QuantScheme::new(QuantValue::F32, QuantStore::Native),
            storage_elem: elem,
            dims: dims.to_vec(),
            codebook: None,
            projection: ProjectionKind::Direct,
            roles: ColumnRoles::Single,
            is_scalar: false,
        }
    }

    fn scalar(id: u16, elem: ElemType) -> OperandSpec {
        OperandSpec {
            id: TensorId::new(id),
            scheme: QuantScheme::new(QuantValue::F32, QuantStore::Native),
            storage_elem: elem,
            dims: Vec::new(),
            codebook: None,
            projection: ProjectionKind::Direct,
            roles: ColumnRoles::Single,
            is_scalar: true,
        }
    }

    fn sum_composition(rows: usize, cols: usize) -> ProblemComposition {
        ProblemComposition {
            space: Space::new(&[(R, rows), (K, cols)]),
            operands: vec![tensor(0, &[R, K], F32), tensor(1, &[R], F32)],
            nodes: vec![ProblemNode {
                id: NodeId::new(0),
                problem: ElementaryProblem::Reduce {
                    algebra: Algebra::Add,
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
        }
    }

    fn topk_composition(
        rows: usize,
        cols: usize,
        k: usize,
        runtime_k: Option<ElemType>,
        with_indices: bool,
    ) -> ProblemComposition {
        let mut operands = vec![tensor(0, &[R, K], F32), tensor(1, &[R, S], F32)];
        let mut inputs = vec![TensorId::new(0)];
        let mut outputs = vec![TensorId::new(1)];
        let mut runtime_k_input = None;
        if let Some(elem) = runtime_k {
            operands.push(scalar(2, elem));
            inputs.push(TensorId::new(2));
            runtime_k_input = Some(TensorId::new(2));
        }
        if with_indices {
            operands.push(tensor(3, &[R, S], U32));
            outputs.push(TensorId::new(3));
        }
        ProblemComposition {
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
        }
    }

    #[test]
    fn sum_prepares_across_all_four_scopes_and_ignores_dynamic_extents() {
        let hw = devices::h100();
        let stage_a = ExecutionPlan::compile(&hw, sum_composition(4, 256), &[])
            .expect("compiles")
            .stages()[0]
            .clone();
        let stage_b = ExecutionPlan::compile(&hw, sum_composition(32, 1024), &[])
            .expect("compiles")
            .stages()[0]
            .clone();
        assert_eq!(stage_a.problem.pattern, Pattern::RowReduction);

        let unit = UnitLaunchPreparer::new();
        let u_s = ScopeSettings::Unit(UnitCompositionSettings::DEFAULT);
        assert!(!unit.prepare_settings(&hw, &stage_a).is_empty());
        let u_a = unit.prepare(&hw, &stage_a, &u_s, None).expect("unit");
        let u_b = unit.prepare(&hw, &stage_b, &u_s, None).expect("unit");
        assert!(u_a.blueprint.unit_reduce_at(0).is_some());
        assert_eq!(u_a.blueprint, u_b.blueprint);

        let plane = PlaneLaunchPreparer::new();
        let p_s = ScopeSettings::Plane(PlaneCompositionSettings::DEFAULT);
        assert!(!plane.prepare_settings(&hw, &stage_a).is_empty());
        let p_a = plane.prepare(&hw, &stage_a, &p_s, None).expect("plane");
        assert!(p_a.blueprint.plane_shuffle_reduce_at(0).is_some());

        let cube = CubeLaunchPreparer::new();
        let c_s = ScopeSettings::Cube(CubeCompositionSettings::DEFAULT);
        assert!(!cube.prepare_settings(&hw, &stage_a).is_empty());
        let c_a = cube.prepare(&hw, &stage_a, &c_s, None).expect("cube");
        assert!(c_a.blueprint.cube_staged_reduce_at(0).is_some());

        let hc = HypercubeLaunchPreparer::new();
        let h_s = ScopeSettings::Hypercube(HypercubeCompositionSettings::DEFAULT);
        assert!(!hc.prepare_settings(&hw, &stage_a).is_empty());
        let h_a = hc.prepare(&hw, &stage_a, &h_s, None).expect("hypercube");
        assert!(h_a.blueprint.hypercube_last_arrival_reduce_at(0).is_some());
        assert!(h_a.workspace_bytes > 0);
    }

    #[test]
    fn unit_prepares_without_features_while_plane_cube_and_hypercube_decline() {
        let hw = devices::wgpu_no_subgroups();
        let stage = ExecutionPlan::compile(&hw, sum_composition(4, 128), &[])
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
        let max_comp = ProblemComposition {
            space: Space::new(&[(R, 4), (K, 512)]),
            operands: vec![tensor(0, &[R, K], F32), tensor(1, &[R], F32)],
            nodes: vec![ProblemNode {
                id: NodeId::new(0),
                problem: ElementaryProblem::Reduce {
                    algebra: Algebra::Max,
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
        };
        let stage = ExecutionPlan::compile(&hw, max_comp, &[])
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
        let stage = ExecutionPlan::compile(&hw, topk_composition(4, 64, 4, Some(U32), true), &[])
            .expect("compiles")
            .stages()[0]
            .clone();
        assert_eq!(stage.problem.pattern, Pattern::RadixSelect);
        let specs = extract_reduce(&stage).expect("extracts topk");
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

        let bad_k = ExecutionPlan::compile(&hw, topk_composition(4, 64, 4, Some(F32), false), &[])
            .expect("compiles")
            .stages()[0]
            .clone();
        assert_eq!(
            extract_reduce(&bad_k).err(),
            Some(cubecl::tile::launch::Decline::Unserved {
                why: INVALID_RUNTIME_K
            })
        );
    }

    #[test]
    fn sum_with_two_outputs_declines_indices_and_sink_contract_enforced() {
        let hw = devices::h100();
        let bad = ProblemComposition {
            space: Space::new(&[(R, 4), (K, 32)]),
            operands: vec![
                tensor(0, &[R, K], F32),
                tensor(1, &[R], F32),
                tensor(2, &[R], U32),
            ],
            nodes: vec![ProblemNode {
                id: NodeId::new(0),
                problem: ElementaryProblem::Reduce {
                    algebra: Algebra::Add,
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
        };
        let bad_stage = ExecutionPlan::compile(&hw, bad, &[])
            .expect("compiles")
            .stages()[0]
            .clone();
        assert_eq!(
            extract_reduce(&bad_stage).err(),
            Some(cubecl::tile::launch::Decline::Unserved {
                why: UNSUPPORTED_INDICES
            })
        );

        let stage = ExecutionPlan::compile(&hw, sum_composition(4, 64), &[])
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
}
