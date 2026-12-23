use crate::kernels::{
    LaneCountLimits, REDUCED, ReduceBinding, ReduceBlueprint, ReducePlanner, ReduceRoutine,
    ReduceRoutineProblem, ReduceStagingShape,
};
use cubecl::client::Client;
use cubecl::ir::Type;
use cubecl::ir::features::AtomicUsage;
use cubecl::prelude::{ComptimeOptionArgs, LaunchArg};
use cubecl::tile::Launcher;
use cubecl::tile::kind::Write;
use cubecl::tile::launch::{
    Bound, Buffered, Decline, DestinationLaunch, TileOperand, Vectorization,
};
use cubecl::tile::space::ComputeScope;
use cubek_compose::{
    CompositionBlueprint, KernelOperandsLaunch, ReduceMicrokernel, hypercube_composition_kernel,
};
use cubek_microkernel::reduce::cube::CubeStagedReduceMicrokernelSettings;
use cubek_microkernel::reduce::hypercube::HypercubeAtomicReduceMicrokernel;
use cubek_microkernel::reduce::{ReduceCarrierFamily, ReduceOperand};
use cubek_std::Hardware;
use cubek_std::microkernel::{CubeStaging, GlobalStream, KernelEstimate, Microkernel};
use cubek_std::routine::{CubeResources, Grid, Routine};
use cubek_std::scope::Scope;

/// Every row split into parts along the reduced dim, a cube a part, which reduces it as the cube
/// routine reduces a row and adds its total into the output: a sum of few rows, too long for one
/// cube each to keep the device busy, as a whole tensor summed into one value.
///
/// [`ReduceExecutor::execute_zeroed_atomic`](crate::kernels::ReduceExecutor::execute_zeroed_atomic)
/// and its unbound twin zero the output with
/// [`UnitDirectZeroReduceRoutine`](crate::kernels::UnitDirectZeroReduceRoutine) first.
///
/// # Assumptions
///
/// - The output holds zero before [`launch`](ReduceRoutine::launch) or
///   [`dispatch`](ReduceRoutine::dispatch) runs, since it only ever adds.
#[derive(Debug, Clone, Copy, Default)]
pub struct HypercubeAtomicReduceRoutine;

/// What a measurement settles for the atomic hypercube: each cube's microkernel, and the lines a
/// unit reads of a part, which set how many cubes add into one row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HypercubeAtomicReduceSettings {
    pub microkernel: CubeStagedReduceMicrokernelSettings,
    pub unit_line_count: usize,
}

impl HypercubeAtomicReduceSettings {
    /// Lines each unit reads of a part, the longest parts first: the fewest atomic adds that still
    /// spread a row over the device.
    pub const UNIT_LINE_COUNTS: [usize; 3] = [32, 8, 2];
}

impl core::fmt::Display for HypercubeAtomicReduceSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "{} unit_lines={}",
            self.microkernel, self.unit_line_count
        )
    }
}

pub type HypercubeAtomicReduceBlueprint = ReduceBlueprint<HypercubeAtomicReduceMicrokernel>;

impl Routine for HypercubeAtomicReduceRoutine {
    type Problem = ReduceRoutineProblem;
    type Microkernel = HypercubeAtomicReduceMicrokernel;
    type Settings = HypercubeAtomicReduceSettings;
    type Blueprint = HypercubeAtomicReduceBlueprint;
    type Partitioning = ();

    /// Each cube microkernel setting crossed with
    /// [`UNIT_LINE_COUNTS`](HypercubeAtomicReduceSettings::UNIT_LINE_COUNTS).
    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        ReducePlanner::each_microkernel_with(
            HypercubeAtomicReduceMicrokernel::settings(hw),
            HypercubeAtomicReduceSettings::UNIT_LINE_COUNTS,
            |microkernel, unit_line_count| HypercubeAtomicReduceSettings {
                microkernel,
                unit_line_count,
            },
        )
    }

    fn vectorize(
        microkernel: &HypercubeAtomicReduceMicrokernel,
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
        HypercubeAtomicReduceMicrokernel::admits(&problem.work_item())?;
        ReducePlanner::plan_admission(hw, problem)?;
        if !hw
            .properties
            .atomic_type_usage(Type::atomic(problem.elements.out))
            .contains(AtomicUsage::Add)
        {
            return Err(Decline::DeviceLacks {
                why: "the device has no atomic add for the output's element",
            });
        }
        let microkernel = HypercubeAtomicReduceMicrokernel::best(
            hw,
            &problem.work_item(),
            &settings.microkernel,
        )?;
        let part = microkernel.part();
        let lane_count = Self::lane_count(
            hw,
            problem,
            &microkernel,
            LaneCountLimits {
                widest_line: problem.work_item().widest_line(hw),
                ..Default::default()
            },
        )?;
        let cube = CubeResources {
            plane_width: part.units() as u32,
            shared_memory: part.shared_memory_bytes_at_lane_count(lane_count),
        };
        let (partitioning, grid) = ReducePlanner::plan_split_launch(
            hw,
            problem,
            |_| problem.space(),
            cube,
            settings.unit_line_count,
            lane_count,
        )?;
        let composed = CompositionBlueprint::for_reduce(
            Scope::Hypercube,
            ReduceMicrokernel::HypercubeAtomic(microkernel),
        );
        Ok((
            ReduceBlueprint {
                microkernel,
                partitioning,
                lane_count,
                composed,
            },
            grid,
        ))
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
        let input_elems = box_rows * part_len;
        let run_elements =
            (planes.width * blueprint.lane_count).min(problem.line_stays_in().max(1));
        let out_cells = box_rows * problem.operation.written_per_row();
        let shared_bytes = blueprint
            .microkernel
            .part()
            .shared_memory_bytes_at_lane_count(blueprint.lane_count)
            as u64;
        estimate.staging = Some(CubeStaging::from(ReduceStagingShape {
            operation_count: input_elems as f64,
            reads: vec![GlobalStream::new(
                (input_elems * problem.elements.input.size()) as u64,
                run_elements.max(1) * problem.elements.input.size(),
            )],
            writes: vec![GlobalStream::new(
                (out_cells * problem.elements.out.size()) as u64,
                blueprint.lane_count.max(1) * problem.elements.out.size(),
            )],
            shared_read_bytes: shared_bytes,
            shared_write_bytes: shared_bytes,
            drain_atomic_count: out_cells as u64,
        }));
    }
}

impl ReduceRoutine for HypercubeAtomicReduceRoutine {
    const NAME: &'static str = "hypercube-atomic-reduce";

    type Out = Bound;

    fn out_arg(out: Bound) -> Bound {
        out
    }

    fn dispatch<F: ReduceCarrierFamily, I: TileOperand>(
        problem: &ReduceRoutineProblem,
        client: &Client,
        launcher: &Launcher,
        binding: ReduceBinding<<I::Arg as LaunchArg>::RuntimeArg, Bound>,
        blueprint: HypercubeAtomicReduceBlueprint,
        grid: Grid,
    ) -> Result<(), Decline> {
        let elements = problem.elements;
        let composed = blueprint.composed;
        // SAFETY: both operands are bound through the launcher, which masks the reads and writes
        // of a tile the problem's edge cuts short, and the kernel indexes no buffer but through
        // its tiles; the output only receives atomic adds. Its shared memory is the slots its
        // microkernel declares, which the grid counted.
        unsafe {
            hypercube_composition_kernel::launch_unchecked::<Buffered, I>(
                client,
                grid.launch.cube_count,
                grid.launch.cube_dim,
                blueprint.lane_count,
                KernelOperandsLaunch::empty(),
                ComptimeOptionArgs::Some(binding.input),
                Buffered::arg((binding.out, Write::Accumulate)),
                ComptimeOptionArgs::None,
                ComptimeOptionArgs::None,
                ComptimeOptionArgs::None,
                ComptimeOptionArgs::None,
                ComptimeOptionArgs::None,
                launcher.partitioning_arg(),
                composed,
                [
                    elements.accumulator,
                    elements.input,
                    elements.out,
                    elements.out,
                ],
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testing::{ReduceScopeChecker, Reduction, bound_back, unbound_tensors};
    use crate::kernels::{ReduceExecutor, ReduceKernel, ReduceTensors};
    use cubecl::prelude::TensorBinding;
    use cubecl::tile::launch::StoredTileOperand;
    use cubek_microkernel::reduce::ReduceOperation;
    use cubek_microkernel::reduce::cube::CubeStagedReduceMicrokernel;
    use cubek_std::devices;
    use cubek_test_utils::ScopeChecker;

    declines_lacking_every_feature!(HypercubeAtomicReduceRoutine);
    names_its_setting!(HypercubeAtomicReduceRoutine, "planes=4 unit_lines=32");
    estimates_its_microkernel!(
        HypercubeAtomicReduceRoutine,
        ReduceRoutineProblem::work_item
    );

    #[test]
    fn declines_a_max_for_the_item_first() {
        let hw = devices::lacking_every_feature(devices::m2_pro());
        let problem = ReduceRoutineProblem::dense(&[4, 4096], 1, ReduceOperation::Max);
        let settings = HypercubeAtomicReduceRoutine::settings(&devices::m2_pro())[0];
        let prepared = HypercubeAtomicReduceRoutine::prepare(&hw, &problem, &settings).map(|_| ());
        assert_eq!(
            prepared,
            HypercubeAtomicReduceMicrokernel::admits(&problem.work_item())
        );
    }

    #[test]
    fn declines_a_max() {
        let hw = devices::m2_pro();
        let problem = ReduceRoutineProblem::dense(&[4, 4096], 1, ReduceOperation::Max);
        let settings = HypercubeAtomicReduceRoutine::settings(&hw)[0];
        let prepared = HypercubeAtomicReduceRoutine::prepare(&hw, &problem, &settings).map(|_| ());
        assert!(
            matches!(
                prepared,
                Err(Decline::Unserved { .. }
                    | Decline::DeviceLacks { .. }
                    | Decline::FormatUnserved { .. }
                    | Decline::ShapeUnserved { .. }
                    | Decline::InputUnserved { .. })
            ),
            "{prepared:?}"
        );
    }

    #[test]
    fn each_microkernel_setting_reads_its_longest_parts_first() {
        let hw = devices::m2_pro();
        let expected: Vec<HypercubeAtomicReduceSettings> =
            CubeStagedReduceMicrokernel::settings(&hw)
                .into_iter()
                .flat_map(|microkernel| {
                    HypercubeAtomicReduceSettings::UNIT_LINE_COUNTS.map(|unit_line_count| {
                        HypercubeAtomicReduceSettings {
                            microkernel,
                            unit_line_count,
                        }
                    })
                })
                .collect();
        assert_eq!(HypercubeAtomicReduceRoutine::settings(&hw), expected);
    }

    fn sum(shape: &[usize], axis: usize) -> Reduction {
        Reduction {
            shape: shape.to_vec(),
            axis,
            operation: ReduceOperation::Sum,
        }
    }

    fn launch_pinned(hw: &Hardware, tensors: &ReduceTensors) -> Result<(), Decline> {
        ReduceExecutor::execute_kernel(ReduceKernel::HypercubeAtomic, hw, tensors)
    }

    fn launch_zeroed_unbound(
        client: &Client,
        input: TensorBinding,
        out: TensorBinding,
        reduction: &Reduction,
    ) -> Result<(), Decline> {
        let tensors =
            unbound_tensors::<HypercubeAtomicReduceRoutine>(client, &input, out, reduction)?;
        let hw = Hardware::from_client(client);
        let prepared = HypercubeAtomicReduceRoutine::prepare_first_served(&hw, tensors.problem())?;
        ReduceExecutor::execute_zeroed_atomic_unbound::<StoredTileOperand>(
            &hw,
            &tensors,
            prepared,
            bound_back(input),
        )
    }

    #[test]
    fn sums_rows_along_the_contiguous_dim() {
        ReduceScopeChecker::buffers(launch_pinned).check([sum(&[2, 3, 5000], 2)]);
    }

    #[test]
    fn sums_rows_across_the_contiguous_dim() {
        ReduceScopeChecker::buffers(launch_pinned).check([sum(&[3, 2100, 4], 1)]);
    }

    #[test]
    fn sums_rows_unbound() {
        ReduceScopeChecker::unbound(launch_zeroed_unbound).check([sum(&[2, 3, 5000], 2)]);
    }
}
