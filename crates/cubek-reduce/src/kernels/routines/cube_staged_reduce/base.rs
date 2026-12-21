use crate::kernels::{
    BATCH, ReduceBinding, ReduceBlueprint, ReducePlanner, ReduceRoutine, ReduceRoutineProblem,
};
use cubecl::client::Client;
use cubecl::prelude::LaunchArg;
use cubecl::tile::Launcher;
use cubecl::tile::launch::{Bound, Decline, TileOperand, Vectorization};
use cubek_compose::{CompositionBlueprint, ReduceMicrokernel, cube_composition_kernel};
use cubek_microkernel::reduce::cube::{
    CubeStagedReduceMicrokernel, CubeStagedReduceMicrokernelSettings,
};
use cubek_microkernel::reduce::{ReduceCarrierFamily, ReduceOperand};
use cubek_std::Hardware;
use cubek_std::microkernel::{KernelEstimate, Microkernel};
use cubek_std::routine::{CubeResources, Grid, Routine};
use cubek_std::scope::Scope;

/// Every owner a cube, whose units reduce its rows together: few long rows, a cube each. Where its
/// units all read one line of rows, they are the cube's `x`, as many as its microkernel's planes
/// hold, which the hardware splits into planes; where they spread across several, its `x` is a
/// plane. Its cubes run along [`BATCH`].
#[derive(Debug, Clone, Copy, Default)]
pub struct CubeStagedReduceRoutine;

/// The cube microkernel's planes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedReduceSettings {
    pub microkernel: CubeStagedReduceMicrokernelSettings,
}

impl core::fmt::Display for CubeStagedReduceSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}", self.microkernel)
    }
}

pub type CubeStagedReduceBlueprint = ReduceBlueprint<CubeStagedReduceMicrokernel>;

impl Routine for CubeStagedReduceRoutine {
    type Problem = ReduceRoutineProblem;
    type Microkernel = CubeStagedReduceMicrokernel;
    type Settings = CubeStagedReduceSettings;
    type Blueprint = CubeStagedReduceBlueprint;
    type Partitioning = ();

    /// Its microkernel's planes: it has no knob of its own.
    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        CubeStagedReduceMicrokernel::settings(hw)
            .into_iter()
            .map(|microkernel| CubeStagedReduceSettings { microkernel })
            .collect()
    }

    fn vectorize(
        microkernel: &CubeStagedReduceMicrokernel,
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
        let (microkernel, lane_count) =
            best_microkernel!(CubeStagedReduceMicrokernel, hw, problem, settings);
        let microkernel = microkernel.across_rows(hw, lane_count, problem.row_count());
        let levels = microkernel
            .levels(&problem.owner_box_at_lane_count(lane_count))
            .cubes(&[BATCH])
            .build();
        let cube = CubeResources {
            plane_width: microkernel.launch_plane_width() as u32,
            shared_memory: microkernel.shared_memory_bytes_at_lane_count(lane_count),
        };
        let (partitioning, grid) = ReducePlanner::place(hw, problem.space(), levels, cube)?;
        let composed = CompositionBlueprint::for_reduce(
            Scope::Cube,
            ReduceMicrokernel::CubeStaged(microkernel),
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
        let cube_boxes = blueprint
            .microkernel
            .lines_across()
            .min(problem.row_box_count_at_lane_count(blueprint.lane_count))
            .max(1);
        let cube_rows = (cube_boxes * problem.box_row_count_at_lane_count(blueprint.lane_count))
            .min(problem.row_count())
            .max(1);
        let run_elements =
            (planes.width * blueprint.lane_count).min(problem.line_stays_in().max(1));
        let shared_bytes = blueprint
            .microkernel
            .shared_memory_bytes_at_lane_count(blueprint.lane_count)
            as u64;
        estimate.staging = Some(ReducePlanner::plan_whole_row_staging(
            problem,
            cube_rows,
            run_elements,
            shared_bytes,
        ));
    }
}

impl ReduceRoutine for CubeStagedReduceRoutine {
    const NAME: &'static str = "cube-staged-reduce";

    type Out = Bound;

    fn out_arg(out: Bound) -> Bound {
        out
    }

    fn dispatch<F: ReduceCarrierFamily, I: TileOperand>(
        problem: &ReduceRoutineProblem,
        client: &Client,
        launcher: &Launcher,
        binding: ReduceBinding<<I::Arg as LaunchArg>::RuntimeArg, Bound>,
        blueprint: CubeStagedReduceBlueprint,
        grid: Grid,
    ) -> Result<(), Decline> {
        let lane_count = blueprint.lane_count;
        launch_reduce_kernel!(
            cube_composition_kernel,
            blueprint.composed,
            I,
            problem,
            client,
            launcher,
            binding,
            lane_count,
            grid
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::ReduceExecutor;
    use crate::kernels::testing::{BufferLaunch, UnboundLaunch, launch_unbound};
    use cubek_microkernel::reduce::ReduceOperation;
    use cubek_std::devices;
    use std::sync::Arc;

    prepares_more_row_axes_than_the_grid_holds!(CubeStagedReduceRoutine);
    declines_lacking_every_feature!(CubeStagedReduceRoutine);
    names_its_setting!(CubeStagedReduceRoutine, "planes=4");
    estimates_its_microkernel!(CubeStagedReduceRoutine, ReduceRoutineProblem::work_item);

    #[test]
    fn prepares_without_device_memory_scope() {
        let hw = {
            let mut hw = devices::m2_pro();
            devices::features(&mut hw).device_memory_scope = false;
            hw
        };
        let problem = ReduceRoutineProblem::dense(&[4, 4096], 1, ReduceOperation::ArgMax);
        let settings = CubeStagedReduceRoutine::settings(&hw)[0];
        let prepared = CubeStagedReduceRoutine::prepare(&hw, &problem, &settings).map(|_| ());
        assert!(prepared.is_ok(), "{prepared:?}");
    }

    #[test]
    fn caps_across_rows_to_fit_tight_shared_memory() {
        let mut hw = devices::m2_pro();
        Arc::make_mut(&mut hw.properties)
            .hardware
            .max_shared_memory_size = 4 * 1024;
        let problem =
            ReduceRoutineProblem::dense(&[256, 256], 0, ReduceOperation::ArgTopK { k: 16 });
        let settings = CubeStagedReduceRoutine::settings(&hw)[0];
        let (blueprint, _) = CubeStagedReduceRoutine::prepare(&hw, &problem, &settings)
            .expect("capped lines_across fits tight shared memory");
        assert!(
            blueprint
                .microkernel
                .shared_memory_bytes_at_lane_count(blueprint.lane_count)
                <= hw.shared_memory_budget()
        );
        assert!(blueprint.microkernel.lines_across() >= 1);
    }

    const LAUNCH: BufferLaunch = ReduceExecutor::execute_first_served::<CubeStagedReduceRoutine>;
    const UNBOUND: UnboundLaunch = launch_unbound::<CubeStagedReduceRoutine>;

    reduces_each_dim!(LAUNCH, UNBOUND);
    reduces_more_row_axes_than_the_grid_has!(LAUNCH);
    reduces_with_indices!(LAUNCH);
}
