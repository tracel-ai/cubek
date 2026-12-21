use crate::kernels::composition::ReducePreparer;
use crate::kernels::{
    PARTIALS, REDUCED, ReduceBinder, ReduceBinding, ReduceBlueprint, ReducePlanner, ReduceRoutine,
    ReduceRoutineProblem, ReduceStagingShape, ReduceWorkspaceCapacity,
    WORKSPACE_CHECKED_BY_PREPARE,
};
use cubecl::client::Client;
use cubecl::ir::features::AtomicUsage;
use cubecl::ir::{ElemType, Type, UIntKind};
use cubecl::prelude::{ComptimeOptionArgs, LaunchArg};
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::kind::Write;
use cubecl::tile::launch::{
    Bound, Buffered, Decline, DestinationLaunch, TileOperand, Vectorization,
};
use cubecl::tile::layout::ElemAlignment;
use cubecl::tile::space::ComputeScope;
use cubecl::tile::{Launcher, Partitioning};
use cubek_compose::settings::HypercubeReduceMode;
use cubek_compose::{
    KernelOperandsLaunch, MicrokernelNode, ReduceMicrokernel, StagePlan,
    hypercube_composition_kernel,
};
use cubek_microkernel::reduce::cube::CubeStagedReduceMicrokernelSettings;
use cubek_microkernel::reduce::hypercube::HypercubeLastArrivalReduceMicrokernel;
use cubek_microkernel::reduce::{ReduceCarrierFamily, ReduceOperand};
use cubek_std::Hardware;
use cubek_std::microkernel::{CubeStaging, GlobalStream, KernelEstimate, Microkernel};
use cubek_std::routine::{Breakable, Grid, Routine};

/// The extents a hypercube launch is handed at run time, which its kernel does not compile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReduceSplitExtents {
    /// Parts a row is split into, a cube each.
    pub part_count: u32,
    /// Values a row holds, which a mean divides by.
    pub value_count: u32,
}

impl ReduceSplitExtents {
    /// The extents of `problem` split by `partitioning`, as a routine prepared it.
    ///
    /// # Assumptions
    ///
    /// - `problem.reduced_extent()` fits in `u32`.
    /// - `partitioning`'s cube box has a positive extent along [`REDUCED`].
    pub fn new(problem: &ReduceRoutineProblem, partitioning: &Partitioning) -> Self {
        let part = partitioning.box_of(ComputeScope::Cube).extent(REDUCED);
        Self {
            part_count: problem.reduced_extent().div_ceil(part) as u32,
            value_count: problem.reduced_extent() as u32,
        }
    }
}

/// Every row split into parts along the reduced dim, a cube a part, which reduces it as the cube
/// routine reduces a row; the last of a row's cubes to finish merges the parts: few rows, too long
/// for one cube each to keep the device busy, as a sampler's argmax over a vocabulary.
///
/// Its cubes run along [`REDUCED`], then [`BATCH`](crate::kernels::BATCH).
#[derive(Debug, Clone, Copy, Default)]
pub struct HypercubeLastArrivalReduceRoutine;

/// What a measurement settles for the last-arrival hypercube: each cube's microkernel, and the
/// lines a unit reads of a part, which set how many partials the last cube merges.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HypercubeLastArrivalReduceSettings {
    pub microkernel: CubeStagedReduceMicrokernelSettings,
    pub unit_line_count: usize,
}

impl HypercubeLastArrivalReduceSettings {
    /// Lines each unit reads of a part, the longest parts first: the fewest partials that still
    /// spread a row over the device.
    pub const UNIT_LINE_COUNTS: [usize; 3] = [32, 8, 2];
}

impl core::fmt::Display for HypercubeLastArrivalReduceSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "{} unit_lines={}",
            self.microkernel, self.unit_line_count
        )
    }
}

pub type HypercubeLastArrivalReduceBlueprint =
    ReduceBlueprint<HypercubeLastArrivalReduceMicrokernel>;

/// Values of a box of rows' partials along the partials dimension, for parts of `part` values: a
/// carrier of the operation's cells a part, each a line `lane_count` wide.
fn partial_count(problem: &ReduceRoutineProblem, part: usize, lane_count: usize) -> usize {
    let cells = problem.reduced_extent().div_ceil(part) * problem.operation.written_per_row();
    cells * problem.row_value_count_at_lane_count(lane_count)
}

impl HypercubeLastArrivalReduceRoutine {
    /// The largest scratch capacity any setting writes for `problem` across every legal vector
    /// width on `hw` ([`ReduceWorkspace::bytes_for`](crate::ReduceWorkspace::bytes_for)).
    pub fn capacity_bound(
        hw: &Hardware,
        problem: &ReduceRoutineProblem,
    ) -> ReduceWorkspaceCapacity {
        let lane_counts = lane_counts_up_to_widest_count(hw.vector_ceiling(problem.elements.input));
        Self::settings(hw)
            .iter()
            .filter_map(|settings| {
                HypercubeLastArrivalReduceMicrokernel::best(
                    hw,
                    &problem.work_item(),
                    &settings.microkernel,
                )
                .ok()
                .map(|microkernel| (microkernel.part().units(), settings.unit_line_count))
            })
            .flat_map(|(units, unit_lines)| {
                lane_counts.iter().map(move |&lane_count| {
                    let part = ReducePlanner::split_part(problem, units, unit_lines, lane_count);
                    capacity_at(problem, part, lane_count)
                })
            })
            .fold(
                ReduceWorkspaceCapacity::default(),
                ReduceWorkspaceCapacity::max,
            )
    }
}

fn capacity_of(
    problem: &ReduceRoutineProblem,
    blueprint: &HypercubeLastArrivalReduceBlueprint,
) -> ReduceWorkspaceCapacity {
    let part = blueprint
        .partitioning
        .box_of(ComputeScope::Cube)
        .extent(REDUCED);
    capacity_at(problem, part, blueprint.lane_count)
}

fn lane_counts_up_to_widest_count(widest_count: usize) -> Vec<usize> {
    const NARROWEST_COUNT: usize = 1;
    core::iter::successors(Some(NARROWEST_COUNT), |lane_count| Some(lane_count * 2))
        .take_while(|lane_count| *lane_count <= widest_count)
        .collect()
}

fn capacity_at(
    problem: &ReduceRoutineProblem,
    part: usize,
    lane_count: usize,
) -> ReduceWorkspaceCapacity {
    let value_count: usize = problem
        .shape_with_reduced_count(partial_count(problem, part, lane_count))
        .iter()
        .product();
    ReduceWorkspaceCapacity {
        value_count,
        index_count: match problem.operation.carrier().carries_indices() {
            true => value_count,
            false => 0,
        },
        arrival_count: problem.row_box_count_at_lane_count(lane_count),
        partials_start_bytes: 0,
        partial_indices_start_bytes: 0,
        arrivals_start_bytes: 0,
    }
}

const WRITES_NO_PARTIALS: Decline = Decline::Unserved {
    why: "the problem writes no partials, which the last-arrival hypercube's parts meet through",
};

const PARTIALS_TOO_SHORT: Decline = Decline::Unserved {
    why: "the partials' buffers hold fewer cells than the parts the rows are split into",
};

const ROW_PAST_32_BITS: Decline = Decline::Unserved {
    why: "a row split across cubes holds more values than 32 bits count",
};

const NO_U32_ATOMIC_COUNTER: Decline = Decline::Unserved {
    why: "the device does not support atomic add and load/store on u32 arrival counters",
};

impl HypercubeLastArrivalReduceRoutine {
    pub(crate) fn prepare_from_stage(
        hw: &Hardware,
        problem: &ReduceRoutineProblem,
        stage: &StagePlan,
        settings: &HypercubeLastArrivalReduceSettings,
    ) -> Result<(HypercubeLastArrivalReduceBlueprint, Grid), Decline> {
        ReducePlanner::plan_admission(hw, problem)?;
        if u32::try_from(problem.reduced_extent()).is_err() {
            return Err(ROW_PAST_32_BITS);
        }
        let u32_atomic = Type::atomic(ElemType::UInt(UIntKind::U32));
        if !hw
            .properties
            .atomic_type_usage(u32_atomic)
            .is_superset(AtomicUsage::Add | AtomicUsage::LoadStore)
        {
            return Err(NO_U32_ATOMIC_COUNTER);
        }
        let capacity = problem.workspace_capacity.ok_or(WRITES_NO_PARTIALS)?;
        let carries_indices = problem.operation.carrier().carries_indices();
        let extra_alignments = workspace_start_alignments(problem, carries_indices);
        let scope_settings = ReducePreparer::hypercube_settings(
            settings.microkernel.plane_count,
            settings.unit_line_count,
            HypercubeReduceMode::LastArrival,
        );
        let extract = |node: &MicrokernelNode| match node {
            MicrokernelNode::Reduce(ReduceMicrokernel::HypercubeLastArrival(mk)) => Some(*mk),
            _ => None,
        };
        let (blueprint, grid) =
            match ReducePreparer::extra_alignments_preserve_start(problem, extra_alignments) {
                true => ReducePreparer::prepare_stage(problem, hw, stage, scope_settings, extract)?,
                false => ReducePreparer::prepare_routine(
                    problem,
                    hw,
                    scope_settings,
                    extra_alignments,
                    extract,
                )?,
            };
        if !capacity.holds(&capacity_of(problem, &blueprint)) {
            return Err(PARTIALS_TOO_SHORT);
        }
        Ok((blueprint, grid))
    }
}

impl Routine for HypercubeLastArrivalReduceRoutine {
    type Problem = ReduceRoutineProblem;
    type Microkernel = HypercubeLastArrivalReduceMicrokernel;
    type Settings = HypercubeLastArrivalReduceSettings;
    type Blueprint = HypercubeLastArrivalReduceBlueprint;
    type Partitioning = ();

    /// Each hypercube microkernel setting crossed with
    /// [`UNIT_LINE_COUNTS`](HypercubeLastArrivalReduceSettings::UNIT_LINE_COUNTS).
    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        ReducePlanner::each_microkernel_with(
            HypercubeLastArrivalReduceMicrokernel::settings(hw),
            HypercubeLastArrivalReduceSettings::UNIT_LINE_COUNTS,
            |microkernel, unit_line_count| HypercubeLastArrivalReduceSettings {
                microkernel,
                unit_line_count,
            },
        )
    }

    fn vectorize(
        microkernel: &HypercubeLastArrivalReduceMicrokernel,
        _partitioning: &(),
        vectorization: &mut Vectorization<ReduceOperand>,
    ) {
        microkernel.vectorize(&(), vectorization);
    }

    fn prepare(
        hw: &Hardware,
        problem: &ReduceRoutineProblem,
        settings: &Self::Settings,
    ) -> Result<(Self::Blueprint, Grid), Decline> {
        ReducePlanner::plan_admission(hw, problem)?;
        if u32::try_from(problem.reduced_extent()).is_err() {
            return Err(ROW_PAST_32_BITS);
        }
        let u32_atomic = Type::atomic(ElemType::UInt(UIntKind::U32));
        if !hw
            .properties
            .atomic_type_usage(u32_atomic)
            .is_superset(AtomicUsage::Add | AtomicUsage::LoadStore)
        {
            return Err(NO_U32_ATOMIC_COUNTER);
        }
        let capacity = problem.workspace_capacity.ok_or(WRITES_NO_PARTIALS)?;
        let carries_indices = problem.operation.carrier().carries_indices();
        let extra_alignments = workspace_start_alignments(problem, carries_indices);
        let scope_settings = ReducePreparer::hypercube_settings(
            settings.microkernel.plane_count,
            settings.unit_line_count,
            HypercubeReduceMode::LastArrival,
        );
        let (blueprint, grid) = ReducePreparer::prepare_routine(
            problem,
            hw,
            scope_settings,
            extra_alignments,
            |node| match node {
                MicrokernelNode::Reduce(ReduceMicrokernel::HypercubeLastArrival(mk)) => Some(*mk),
                _ => None,
            },
        )?;
        if !capacity.holds(&capacity_of(problem, &blueprint)) {
            return Err(PARTIALS_TOO_SHORT);
        }
        Ok((blueprint, grid))
    }

    fn estimate(
        problem: &ReduceRoutineProblem,
        blueprint: &Self::Blueprint,
        grid: &Grid,
        estimate: &mut KernelEstimate,
    ) {
        let (item, planes) = ReducePlanner::estimated_work(problem, grid);
        blueprint.microkernel.estimate(&item, &(), planes, estimate);
        let box_rows = problem.box_row_count_at_lane_count(blueprint.lane_count);
        let part_len = blueprint
            .partitioning
            .box_of(ComputeScope::Cube)
            .extent(REDUCED)
            .min(problem.reduced_extent());
        let part_count = ReduceSplitExtents::new(problem, &blueprint.partitioning)
            .part_count
            .max(1) as usize;
        let input_elems = box_rows * part_len;
        let run_elements =
            (planes.width * blueprint.lane_count).min(problem.line_stays_in().max(1));
        let partial_elems = box_rows
            * problem.operation.written_per_row()
            * problem.row_value_count_at_lane_count(blueprint.lane_count);
        let acc_size = problem.elements.accumulator.size();

        // Amortize the last cube's partial reads and output writes across all `part_count` cubes.
        let mut reads = vec![
            GlobalStream::new(
                (input_elems * problem.elements.input.size()) as u64,
                run_elements.max(1) * problem.elements.input.size(),
            ),
            GlobalStream::new(
                (partial_elems * acc_size) as u64,
                blueprint.lane_count.max(1) * acc_size,
            ),
        ];
        let mut writes = vec![GlobalStream::new(
            (partial_elems * acc_size) as u64,
            blueprint.lane_count.max(1) * acc_size,
        )];
        push_partial_index_streams(
            problem.operation.carrier().carries_indices(),
            &mut reads,
            &mut writes,
            partial_elems,
            blueprint.lane_count,
        );
        let out_cells = box_rows * problem.operation.written_per_row();
        writes.push(GlobalStream::new(
            ((out_cells * problem.elements.out.size()) / part_count).max(1) as u64,
            blueprint.lane_count.max(1) * problem.elements.out.size(),
        ));
        push_output_index_stream(
            problem.indices,
            &mut writes,
            out_cells,
            part_count,
            blueprint.lane_count,
        );
        let shared_bytes = blueprint
            .microkernel
            .shared_memory_bytes_at_lane_count(blueprint.lane_count)
            as u64;
        estimate.staging = Some(CubeStaging::from(ReduceStagingShape {
            operation_count: (input_elems + partial_elems) as f64,
            reads,
            writes,
            shared_read_bytes: shared_bytes,
            shared_write_bytes: shared_bytes,
            drain_atomic_count: 1,
        }));
    }
}

fn workspace_start_alignments(
    problem: &ReduceRoutineProblem,
    carries_indices: bool,
) -> [Option<ElemAlignment>; 2] {
    let Some(capacity) = problem.workspace_capacity else {
        return [None, None];
    };
    [
        Some(ElemAlignment::at_start(
            capacity.partials_start_bytes,
            problem.elements.accumulator.size(),
        )),
        carries_indices.then(|| {
            ElemAlignment::at_start(capacity.partial_indices_start_bytes, size_of::<u32>())
        }),
    ]
}

fn push_partial_index_streams(
    carries_indices: bool,
    reads: &mut Vec<GlobalStream>,
    writes: &mut Vec<GlobalStream>,
    partial_elems: usize,
    lane_count: usize,
) {
    if !carries_indices {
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
    indices: Option<crate::kernels::ReduceIndices>,
    writes: &mut Vec<GlobalStream>,
    out_cells: usize,
    part_count: usize,
    lane_count: usize,
) {
    let Some(indices) = indices else {
        return;
    };
    writes.push(GlobalStream::new(
        ((out_cells * indices.element.size()) / part_count).max(1) as u64,
        lane_count.max(1) * indices.element.size(),
    ));
}

impl ReduceRoutine for HypercubeLastArrivalReduceRoutine {
    const NAME: &'static str = "hypercube-last-arrival-reduce";

    type Out = Bound;

    fn out_arg(out: Bound) -> Bound {
        out
    }

    fn dispatch<F: ReduceCarrierFamily, I: TileOperand>(
        problem: &ReduceRoutineProblem,
        client: &Client,
        launcher: &Launcher,
        binding: ReduceBinding<<I::Arg as LaunchArg>::RuntimeArg, Bound>,
        blueprint: HypercubeLastArrivalReduceBlueprint,
        grid: Grid,
    ) -> Result<(), Decline> {
        let extents = ReduceSplitExtents::new(problem, &blueprint.partitioning);
        let Some(workspace) = binding.workspace.clone() else {
            return Breakable::broken(WORKSPACE_CHECKED_BY_PREPARE);
        };
        let partial_count = blueprint.partitioning.space().extent(PARTIALS);
        let partial_shape = problem.shape_with_reduced_count(partial_count);
        let partial_strides = partial_strides(problem, &partial_shape);
        let counter = ElemType::UInt(UIntKind::U32);
        if !workspace
            .arrivals
            .offset_start
            .unwrap_or(0)
            .is_multiple_of(size_of::<u32>() as u64)
        {
            return Breakable::broken("reduce workspace arrivals start on a 4-byte boundary");
        }
        let partials = TensorHandle::new(
            workspace.partials,
            partial_shape.clone(),
            partial_strides.clone(),
            problem.elements.accumulator,
        );
        let row_boxes = problem.row_box_count_at_lane_count(blueprint.lane_count);
        let arrivals = TensorHandle::new_contiguous([row_boxes], workspace.arrivals, counter);
        let bind_partials = |handle: TensorHandle, element| {
            ReduceBinder::bind_at(
                launcher,
                problem,
                handle.binding(),
                PARTIALS,
                element,
                blueprint.lane_count,
            )
        };
        let partials = bind_partials(partials, problem.elements.accumulator)?;
        let partial_indices = problem
            .operation
            .carrier()
            .carries_indices()
            .then(|| {
                let handle = TensorHandle::new(
                    workspace.partial_indices,
                    partial_shape,
                    partial_strides,
                    counter,
                );
                bind_partials(handle, counter)
            })
            .transpose()?;
        let arrivals = arrivals.binding().into_tensor_arg().into_buffer_arg();
        let composed = blueprint.composed;
        let operands =
            KernelOperandsLaunch::two_u32_scalars(extents.part_count, extents.value_count);
        let elements = ReducePreparer::compose_elements(problem);
        // SAFETY: every tensor is bound through the launcher, which masks overhanging accesses;
        // `partials`, `partial_indices`, and zeroed `arrivals` match the prepared capacity; shared
        // memory matches what `grid` counted.
        unsafe {
            hypercube_composition_kernel::launch_unchecked::<Buffered, I>(
                client,
                grid.launch.cube_count,
                grid.launch.cube_dim,
                blueprint.lane_count,
                operands,
                ComptimeOptionArgs::Some(binding.input),
                Buffered::arg((binding.out, Write::Replace)),
                binding.indices.map(|i| Box::new(i.arg())).into(),
                partial_indices.map(|i| Box::new(i.arg())).into(),
                ComptimeOptionArgs::None,
                ComptimeOptionArgs::Some(partials.arg()),
                ComptimeOptionArgs::Some(arrivals),
                launcher.partitioning_arg(),
                composed,
                elements,
            );
        }
        Ok(())
    }
}

/// Contiguous strides for `partial_shape` with the vectorized axis innermost: `PARTIALS` (at
/// `problem.axis`) when `lines_along == REDUCED`, else the contiguous batch axis.
fn partial_strides(problem: &ReduceRoutineProblem, partial_shape: &[usize]) -> Vec<usize> {
    let inner = match problem.lines_along() == REDUCED {
        true => problem.axis,
        false => problem.contiguous.unwrap_or(partial_shape.len() - 1),
    };
    let mut strides = vec![0; partial_shape.len()];
    strides[inner] = 1;
    let mut stride = partial_shape[inner];
    for dim in (0..partial_shape.len()).rev() {
        if dim != inner {
            strides[dim] = stride;
            stride *= partial_shape[dim];
        }
    }
    strides
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testing::{Reduction, arrivals_of, given_workspace, launch_unbound};
    use crate::kernels::{ReduceElements, ReduceTensors};
    use cubecl::ir::FloatKind;
    use cubek_microkernel::reduce::ReduceOperation;
    use cubek_std::devices;
    use cubek_std::routine::ROUTINE_LISTS_NO_SETTING;
    use cubek_test_utils::TestOutcome;

    prepares_more_row_axes_than_the_grid_holds!(HypercubeLastArrivalReduceRoutine);
    declines_lacking_every_feature!(HypercubeLastArrivalReduceRoutine);
    names_its_setting!(HypercubeLastArrivalReduceRoutine, "planes=4 unit_lines=32");
    estimates_its_microkernel!(
        HypercubeLastArrivalReduceRoutine,
        ReduceRoutineProblem::work_item
    );

    fn given_scratch(problem: ReduceRoutineProblem) -> ReduceRoutineProblem {
        ReduceRoutineProblem {
            workspace_capacity: Some(ReduceWorkspaceCapacity::UNBOUNDED),
            ..problem
        }
    }

    #[test]
    fn declines_without_device_memory_scope() {
        let hw = {
            let mut hw = devices::m2_pro();
            devices::features(&mut hw).device_memory_scope = false;
            hw
        };
        let problem = given_scratch(ReduceRoutineProblem::dense(
            &[4, 4096],
            1,
            ReduceOperation::ArgMax,
        ));
        let settings = HypercubeLastArrivalReduceRoutine::settings(&hw)[0];
        let prepared =
            HypercubeLastArrivalReduceRoutine::prepare(&hw, &problem, &settings).map(|_| ());
        assert!(
            matches!(prepared, Err(Decline::Unserved { .. })),
            "{prepared:?}"
        );
    }

    #[test]
    fn declines_without_u32_atomic_counters() {
        let hw = {
            let mut hw = devices::m2_pro();
            devices::features(&mut hw)
                .types
                .atomic
                .remove(&Type::atomic(ElemType::UInt(UIntKind::U32)));
            hw
        };
        let problem = given_scratch(ReduceRoutineProblem::dense(
            &[4, 4096],
            1,
            ReduceOperation::Sum,
        ));
        let settings = HypercubeLastArrivalReduceRoutine::settings(&hw)[0];
        let declined = HypercubeLastArrivalReduceRoutine::prepare(&hw, &problem, &settings)
            .expect_err("device lacks u32 atomics");
        assert_eq!(declined, NO_U32_ATOMIC_COUNTER);
    }

    #[test]
    fn caps_lane_count_by_partials_accumulator_ceiling() {
        let hw = devices::strix_halo(); // f16 ceiling 8, f32 ceiling 4
        let mut problem = given_scratch(ReduceRoutineProblem::dense(
            &[4, 4096],
            1,
            ReduceOperation::Sum,
        ));
        problem.elements = ReduceElements::for_operation(
            ReduceOperation::Sum,
            ElemType::Float(FloatKind::F16),
            None,
        );
        let settings = HypercubeLastArrivalReduceRoutine::settings(&hw)[0];
        let (blueprint, _) = HypercubeLastArrivalReduceRoutine::prepare(&hw, &problem, &settings)
            .expect("strix halo serves f16 sum");
        assert!(blueprint.lane_count <= hw.vector_ceiling(ElemType::Float(FloatKind::F32)));
    }

    #[test]
    fn respects_explicit_f32_accumulator_for_f16_top_k() {
        let hw = devices::h100();
        let mut problem = given_scratch(ReduceRoutineProblem::dense(
            &[1, 151_936],
            1,
            ReduceOperation::ArgTopK { k: 20 },
        ));
        problem.elements = ReduceElements {
            input: ElemType::Float(FloatKind::F16),
            accumulator: ElemType::Float(FloatKind::F32),
            out: ElemType::Float(FloatKind::F16),
        };
        let settings = HypercubeLastArrivalReduceRoutine::settings(&hw)[0];
        let (blueprint, _) = HypercubeLastArrivalReduceRoutine::prepare(&hw, &problem, &settings)
            .expect("h100 serves f16 top-k with f32 accumulator");
        assert_eq!(
            blueprint.microkernel.item().accumulator,
            ElemType::Float(FloatKind::F32)
        );
        assert_eq!(blueprint.lane_count, 1);
    }

    #[test]
    fn declines_without_a_workspace() {
        let hw = devices::m2_pro();
        let problem = ReduceRoutineProblem::dense(&[4, 4096], 1, ReduceOperation::Sum);
        let settings = HypercubeLastArrivalReduceRoutine::settings(&hw)[0];
        let declined = HypercubeLastArrivalReduceRoutine::prepare(&hw, &problem, &settings)
            .expect_err("no workspace was given");
        assert_eq!(declined, WRITES_NO_PARTIALS);
    }

    #[test]
    fn declines_partials_shorter_than_its_parts() {
        let hw = devices::m2_pro();
        let problem = ReduceRoutineProblem {
            workspace_capacity: Some(ReduceWorkspaceCapacity::default()),
            ..ReduceRoutineProblem::dense(&[4, 4096], 1, ReduceOperation::Sum)
        };
        let settings = HypercubeLastArrivalReduceRoutine::settings(&hw)[0];
        let declined = HypercubeLastArrivalReduceRoutine::prepare(&hw, &problem, &settings)
            .expect_err("the partials hold no cell");
        assert_eq!(declined, PARTIALS_TOO_SHORT);
    }

    #[test]
    fn the_bound_holds_the_shortest_parts_partials() {
        let hw = devices::m2_pro();
        let problem = given_scratch(ReduceRoutineProblem::dense(
            &[3, 70001],
            1,
            ReduceOperation::ArgTopK { k: 3 },
        ));
        let settings = *HypercubeLastArrivalReduceRoutine::settings(&hw)
            .last()
            .expect("it lists settings");
        let (blueprint, _) = HypercubeLastArrivalReduceRoutine::prepare(&hw, &problem, &settings)
            .expect("an M2 Pro serves it");
        let needs = capacity_of(&problem, &blueprint);
        let bound = HypercubeLastArrivalReduceRoutine::capacity_bound(&hw, &problem);
        assert!(bound.holds(&needs), "{bound:?} against {needs:?}");
    }

    #[test]
    fn declines_a_row_past_32_bits() {
        let hw = devices::m2_pro();
        let problem = given_scratch(ReduceRoutineProblem::dense(
            &[1, 1 << 32],
            1,
            ReduceOperation::Sum,
        ));
        let settings = HypercubeLastArrivalReduceRoutine::settings(&hw)[0];
        let declined = HypercubeLastArrivalReduceRoutine::prepare(&hw, &problem, &settings)
            .expect_err("32 bits count no such row");
        assert_eq!(declined, ROW_PAST_32_BITS);
    }

    #[test]
    fn workspace_partials_start_offset_narrows_lane_count() {
        let hw = devices::m2_pro();
        let problem = ReduceRoutineProblem {
            workspace_capacity: Some(ReduceWorkspaceCapacity {
                partials_start_bytes: 4,
                ..ReduceWorkspaceCapacity::UNBOUNDED
            }),
            ..ReduceRoutineProblem::dense(&[4, 4096], 1, ReduceOperation::Sum)
        };
        let settings = HypercubeLastArrivalReduceRoutine::settings(&hw)[0];
        let (blueprint, _) = HypercubeLastArrivalReduceRoutine::prepare(&hw, &problem, &settings)
            .expect("offset partials narrow lane count");
        assert_eq!(blueprint.lane_count, 1);
    }

    #[test]
    fn declines_misaligned_arrivals_start_offset() {
        let hw = devices::m2_pro();
        let problem = ReduceRoutineProblem {
            workspace_capacity: Some(ReduceWorkspaceCapacity {
                arrivals_start_bytes: 2,
                ..ReduceWorkspaceCapacity::UNBOUNDED
            }),
            ..ReduceRoutineProblem::dense(&[4, 4096], 1, ReduceOperation::Sum)
        };
        let settings = HypercubeLastArrivalReduceRoutine::settings(&hw)[0];
        let declined = HypercubeLastArrivalReduceRoutine::prepare(&hw, &problem, &settings)
            .expect_err("misaligned arrivals must decline");
        assert_eq!(declined, PARTIALS_TOO_SHORT);
    }

    #[test]
    fn partial_strides_places_partials_innermost_when_lines_along_reduced() {
        let problem = ReduceRoutineProblem {
            contiguous: Some(0),
            ..ReduceRoutineProblem::dense(&[5000, 4], 0, ReduceOperation::Sum)
        };
        assert_eq!(problem.lines_along(), REDUCED);
        assert_eq!(partial_strides(&problem, &[16, 4]), vec![1, 16]);
    }

    #[test]
    fn transposed_non_last_axis_with_unit_stride_reduces_correctly() {
        use crate::{ReduceOutputMode, ReduceWorkspace};
        use cubecl::CubeElement;
        use cubecl::zspace::metadata::Metadata;

        let client = cubecl::test_device().client();
        let hw = Hardware::from_client(&client);
        let shape = [5000usize, 4];
        let axis = 0;
        let f32_elem = ElemType::Float(FloatKind::F32);
        let elements = ReduceElements::for_operation(ReduceOperation::Sum, f32_elem, None);
        let bytes = ReduceWorkspace::bytes_for(
            &client,
            &shape,
            axis,
            ReduceOperation::Sum,
            elements,
            ReduceOutputMode::Single,
        );
        let workspace = ReduceWorkspace {
            partials: client.empty(bytes.partials_bytes.max(4) as usize),
            partial_indices: client.empty(bytes.partial_indices_bytes.max(4) as usize),
            arrivals: client.create_from_slice(u32::as_bytes(&vec![
                0u32;
                (bytes.arrivals_bytes as usize
                    / 4)
                .max(1)
            ])),
        };
        // Column-major `[5000, 4]` with strides `[1, 5000]`: `axis = 0` is stride-1.
        let mut host = vec![0.0f32; shape[0] * shape[1]];
        for col in 0..shape[1] {
            for row in 0..shape[0] {
                host[col * shape[0] + row] = (col + 1) as f32;
            }
        }
        let mut input = TensorHandle::new(
            client.create_from_slice(f32::as_bytes(&host)),
            shape.to_vec(),
            vec![1, shape[0]],
            f32_elem,
        );
        input.metadata = Box::new(Metadata::new(shape.to_vec(), vec![1, shape[0]]));
        let out = TensorHandle::zeros(&client, vec![1, shape[1]], f32_elem);
        let tensors = ReduceTensors::new(
            &client,
            input.binding(),
            out.clone().binding(),
            axis,
            ReduceOperation::Sum,
            elements,
        )
        .expect("transposed reduce tensors")
        .with_workspace(workspace);
        if let Err(refused) = launch_shortest_parts(&hw, &tensors) {
            return TestOutcome::refused(&"transposed hypercube sum", &refused).enforce();
        }
        let got_bytes = client.read_one(out.handle).expect("read reduced output");
        let got = f32::from_bytes(&got_bytes);
        for (col, &val) in got.iter().enumerate() {
            let expected = ((col + 1) * shape[0]) as f32;
            assert!(
                (val - expected).abs() <= 1e-2,
                "col {col}: {val} != {expected}"
            );
        }
    }

    fn launch_shortest_parts(hw: &Hardware, tensors: &ReduceTensors) -> Result<(), Decline> {
        let (blueprint, grid) = HypercubeLastArrivalReduceRoutine::settings(hw)
            .iter()
            .rev()
            .map(|settings| {
                HypercubeLastArrivalReduceRoutine::prepare(hw, tensors.problem(), settings)
            })
            .reduce(|first, next| first.or(next))
            .unwrap_or(Err(ROUTINE_LISTS_NO_SETTING))?;
        HypercubeLastArrivalReduceRoutine::launch(tensors, blueprint, grid)
    }

    #[test]
    fn a_launch_leaves_its_counters_at_zero() {
        let client = cubecl::test_device().client();
        let reduction = Reduction {
            shape: vec![2, 3, 5000],
            axis: 2,
            operation: ReduceOperation::Sum,
        };
        let workspace = given_workspace(&client, &reduction);
        let tensors = ReduceTensors::zeros(&reduction.shape, reduction.axis, reduction.operation)
            .with_workspace(workspace.clone());
        let hw = Hardware::from_client(&client);
        if let Err(refused) = launch_shortest_parts(&hw, &tensors) {
            return TestOutcome::refused(&reduction, &refused).enforce();
        }
        assert!(
            arrivals_of(&client, workspace)
                .iter()
                .all(|count| *count == 0)
        );
    }

    mod along_the_contiguous_dim {
        use super::*;
        every_operation!(launch_shortest_parts, [2, 3, 5000], 2);
    }

    mod across_the_contiguous_dim {
        use super::*;
        every_operation!(launch_shortest_parts, [3, 2100, 4], 1);
    }

    mod rows_of_one_part {
        use super::*;
        every_operation!(launch_shortest_parts, [2, 3, 5000], 1);
    }

    mod unbound {
        use super::*;
        unbound_operations!(
            launch_unbound::<HypercubeLastArrivalReduceRoutine>,
            [2, 3, 5000],
            2
        );
    }

    reduces_more_row_axes_than_the_grid_has!(launch_shortest_parts);
    reduces_with_indices!(launch_shortest_parts);

    #[test]
    fn a_row_is_split_into_as_many_parts_as_cover_it() {
        use cubecl::tile::Levels;
        const PART_VALUE_COUNT: usize = 128;
        let problem = ReduceRoutineProblem::dense(&[2, 300], 1, ReduceOperation::Sum);
        let levels = Levels::leaf(&ReducePlanner::split_owner_box(
            &problem,
            1,
            PART_VALUE_COUNT,
        ))
        .cubes(&[REDUCED, crate::kernels::BATCH])
        .build();
        let partitioning = Partitioning::new(problem.space(), levels);
        let extents = ReduceSplitExtents::new(&problem, &partitioning);
        assert_eq!((extents.part_count, extents.value_count), (3, 300));
    }
}
