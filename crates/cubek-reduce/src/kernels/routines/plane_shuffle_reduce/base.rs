use crate::kernels::composition::ReducePreparer;
use crate::kernels::{
    ReduceBinding, ReduceBlueprint, ReducePlanner, ReduceRoutine, ReduceRoutineProblem,
};
use cubecl::client::Client;
use cubecl::prelude::LaunchArg;
use cubecl::tile::Launcher;
use cubecl::tile::launch::{Bound, Decline, TileOperand, Vectorization};
use cubek_compose::settings::{PlaneCompositionSettings, ScopeSettings};
use cubek_compose::{MicrokernelNode, ReduceMicrokernel, StagePlan, plane_composition_kernel};
use cubek_microkernel::reduce::plane::{
    PlaneShuffleReduceMicrokernel, PlaneShuffleReduceMicrokernelSettings,
};
use cubek_microkernel::reduce::{ReduceCarrierFamily, ReduceOperand};
use cubek_std::Hardware;
use cubek_std::microkernel::{KernelEstimate, Microkernel};
use cubek_std::routine::{Grid, Routine};

/// Every owner a plane of the launch, which reduces its rows with the plane microkernel; the
/// launch groups `plane_count` of them in a cube along the innermost row dimension.
#[derive(Debug, Clone, Copy, Default)]
pub struct PlaneShuffleReduceRoutine;

/// Its microkernel's settings, and how many of the launch's planes a cube holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneShuffleReduceSettings {
    pub microkernel: PlaneShuffleReduceMicrokernelSettings,
    pub plane_count: usize,
}

impl PlaneShuffleReduceSettings {
    /// Planes a cube holds, each plane its own rows, the likeliest fastest first.
    pub const PLANE_COUNTS: [usize; 3] = [4, 1, 8];
}

impl core::fmt::Display for PlaneShuffleReduceSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{} planes={}", self.microkernel, self.plane_count)
    }
}

pub type PlaneShuffleReduceBlueprint = ReduceBlueprint<PlaneShuffleReduceMicrokernel>;

impl PlaneShuffleReduceRoutine {
    pub(crate) fn prepare_from_stage(
        hw: &Hardware,
        problem: &ReduceRoutineProblem,
        stage: &StagePlan,
        settings: &PlaneShuffleReduceSettings,
    ) -> Result<(PlaneShuffleReduceBlueprint, Grid), Decline> {
        ReducePlanner::plan_admission(hw, problem)?;
        let scope_settings = ScopeSettings::Plane(PlaneCompositionSettings {
            planes_per_cube_count: u32::try_from(settings.plane_count).unwrap_or(u32::MAX),
            ..PlaneCompositionSettings::DEFAULT
        });
        ReducePreparer::prepare_stage(problem, hw, stage, scope_settings, |node| match node {
            MicrokernelNode::Reduce(ReduceMicrokernel::PlaneShuffle(mk)) => Some(*mk),
            _ => None,
        })
    }
}

impl Routine for PlaneShuffleReduceRoutine {
    type Problem = ReduceRoutineProblem;
    type Microkernel = PlaneShuffleReduceMicrokernel;
    type Settings = PlaneShuffleReduceSettings;
    type Blueprint = PlaneShuffleReduceBlueprint;
    type Partitioning = ();

    /// Four planes a cube by default, then one and eight.
    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        ReducePlanner::each_microkernel_with(
            PlaneShuffleReduceMicrokernel::settings(hw),
            PlaneShuffleReduceSettings::PLANE_COUNTS,
            |microkernel, plane_count| PlaneShuffleReduceSettings {
                microkernel,
                plane_count,
            },
        )
    }

    fn vectorize(
        microkernel: &PlaneShuffleReduceMicrokernel,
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
        let scope_settings = ScopeSettings::Plane(PlaneCompositionSettings {
            planes_per_cube_count: u32::try_from(settings.plane_count).unwrap_or(u32::MAX),
            ..PlaneCompositionSettings::DEFAULT
        });
        ReducePreparer::prepare_routine(
            problem,
            hw,
            scope_settings,
            [None, None],
            |node| match node {
                MicrokernelNode::Reduce(ReduceMicrokernel::PlaneShuffle(mk)) => Some(*mk),
                _ => None,
            },
        )
    }

    fn estimate(
        problem: &ReduceRoutineProblem,
        blueprint: &Self::Blueprint,
        grid: &Grid,
        estimate: &mut KernelEstimate,
    ) {
        let (item, planes) = ReducePlanner::estimated_work(problem, grid);
        blueprint.microkernel.estimate(&item, &(), planes, estimate);
        let cube_boxes = (planes.count * blueprint.microkernel.lines_across())
            .min(problem.row_box_count_at_lane_count(blueprint.lane_count))
            .max(1);
        let cube_rows = (cube_boxes * problem.box_row_count_at_lane_count(blueprint.lane_count))
            .min(problem.row_count())
            .max(1);
        let run_elements = (blueprint.microkernel.lanes() * blueprint.lane_count)
            .min(problem.line_stays_in().max(1));
        estimate.staging = Some(ReducePlanner::plan_whole_row_staging(
            problem,
            cube_rows,
            run_elements,
            0,
        ));
    }
}

impl ReduceRoutine for PlaneShuffleReduceRoutine {
    const NAME: &'static str = "plane-shuffle-reduce";

    type Out = Bound;

    fn out_arg(out: Bound) -> Bound {
        out
    }

    fn dispatch<F: ReduceCarrierFamily, I: TileOperand>(
        problem: &ReduceRoutineProblem,
        client: &Client,
        launcher: &Launcher,
        binding: ReduceBinding<<I::Arg as LaunchArg>::RuntimeArg, Bound>,
        blueprint: PlaneShuffleReduceBlueprint,
        grid: Grid,
    ) -> Result<(), Decline> {
        let composed = blueprint.composed.clone();
        launch_reduce_kernel!(
            plane_composition_kernel,
            composed,
            I,
            problem,
            client,
            launcher,
            binding,
            blueprint,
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

    prepares_more_row_axes_than_the_grid_holds!(PlaneShuffleReduceRoutine);
    declines_lacking_every_feature!(PlaneShuffleReduceRoutine);
    names_its_setting!(PlaneShuffleReduceRoutine, "default planes=4");
    estimates_its_microkernel!(PlaneShuffleReduceRoutine, ReduceRoutineProblem::work_item);

    const LAUNCH: BufferLaunch = ReduceExecutor::execute_first_served::<PlaneShuffleReduceRoutine>;
    const UNBOUND: UnboundLaunch = launch_unbound::<PlaneShuffleReduceRoutine>;

    reduces_each_dim!(LAUNCH, UNBOUND);
    reduces_more_row_axes_than_the_grid_has!(LAUNCH);
    reduces_with_indices!(LAUNCH);
}
