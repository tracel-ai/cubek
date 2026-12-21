use crate::kernels::composition::ReducePreparer;
use crate::kernels::{
    ReduceBinding, ReduceBlueprint, ReducePlanner, ReduceRoutine, ReduceRoutineProblem,
};
use cubecl::client::Client;
use cubecl::prelude::LaunchArg;
use cubecl::tile::Launcher;
use cubecl::tile::launch::{Bound, Decline, TileOperand, Vectorization};
use cubek_compose::settings::ScopeSettings;
use cubek_compose::{MicrokernelNode, ReduceMicrokernel, StagePlan, unit_composition_kernel};
use cubek_microkernel::reduce::unit::{
    UnitDirectReduceMicrokernel, UnitDirectReduceMicrokernelSettings,
};
use cubek_microkernel::reduce::{ReduceCarrierFamily, ReduceOperand};
use cubek_std::Hardware;
use cubek_std::microkernel::{KernelEstimate, Microkernel};
use cubek_std::routine::{Grid, Routine};

/// Every owner a unit of the launch, which reduces its rows alone: many short rows, a unit each.
/// The launch groups its units in cubes of `plane_count` planes as wide as the device dispatches
/// one.
#[derive(Debug, Clone, Copy, Default)]
pub struct UnitDirectReduceRoutine;

/// Its microkernel's settings, and how many planes of units a cube holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UnitDirectReduceSettings {
    pub microkernel: UnitDirectReduceMicrokernelSettings,
    pub plane_count: usize,
}

impl UnitDirectReduceSettings {
    /// Planes of units a cube holds, each unit its own rows, the likeliest fastest first.
    pub const PLANE_COUNTS: [usize; 3] = [4, 1, 8];
}

impl core::fmt::Display for UnitDirectReduceSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{} planes={}", self.microkernel, self.plane_count)
    }
}

pub type UnitDirectReduceBlueprint = ReduceBlueprint<UnitDirectReduceMicrokernel>;

impl UnitDirectReduceRoutine {
    pub(crate) fn prepare_from_stage(
        hw: &Hardware,
        problem: &ReduceRoutineProblem,
        stage: &StagePlan,
        settings: &UnitDirectReduceSettings,
    ) -> Result<(UnitDirectReduceBlueprint, Grid), Decline> {
        ReducePlanner::plan_admission(hw, problem)?;
        let scope_settings = ScopeSettings::Unit(ReducePreparer::unit_settings_for_planes(
            hw,
            settings.plane_count,
        ));
        ReducePreparer::prepare_stage(problem, hw, stage, scope_settings, |node| match node {
            MicrokernelNode::Reduce(ReduceMicrokernel::UnitDirect(mk)) => Some(*mk),
            _ => None,
        })
    }
}

impl Routine for UnitDirectReduceRoutine {
    type Problem = ReduceRoutineProblem;
    type Microkernel = UnitDirectReduceMicrokernel;
    type Settings = UnitDirectReduceSettings;
    type Blueprint = UnitDirectReduceBlueprint;
    type Partitioning = ();

    /// Four planes of units a cube by default, then one and eight.
    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        ReducePlanner::each_microkernel_with(
            UnitDirectReduceMicrokernel::settings(hw),
            UnitDirectReduceSettings::PLANE_COUNTS,
            |microkernel, plane_count| UnitDirectReduceSettings {
                microkernel,
                plane_count,
            },
        )
    }

    fn vectorize(
        microkernel: &UnitDirectReduceMicrokernel,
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
        let scope_settings = ScopeSettings::Unit(ReducePreparer::unit_settings_for_planes(
            hw,
            settings.plane_count,
        ));
        ReducePreparer::prepare_routine(
            problem,
            hw,
            scope_settings,
            [None, None],
            |node| match node {
                MicrokernelNode::Reduce(ReduceMicrokernel::UnitDirect(mk)) => Some(*mk),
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
        let cube_boxes = (grid.launch.units_per_cube() as usize)
            .min(problem.row_box_count_at_lane_count(blueprint.lane_count))
            .max(1);
        let cube_rows = (cube_boxes * problem.box_row_count_at_lane_count(blueprint.lane_count))
            .min(problem.row_count())
            .max(1);
        estimate.staging = Some(ReducePlanner::plan_whole_row_staging(
            problem,
            cube_rows,
            blueprint.lane_count,
            0,
        ));
    }
}

impl ReduceRoutine for UnitDirectReduceRoutine {
    const NAME: &'static str = "unit-direct-reduce";

    type Out = Bound;

    fn out_arg(out: Bound) -> Bound {
        out
    }

    fn dispatch<F: ReduceCarrierFamily, I: TileOperand>(
        problem: &ReduceRoutineProblem,
        client: &Client,
        launcher: &Launcher,
        binding: ReduceBinding<<I::Arg as LaunchArg>::RuntimeArg, Bound>,
        blueprint: UnitDirectReduceBlueprint,
        grid: Grid,
    ) -> Result<(), Decline> {
        let composed = blueprint.composed.clone();
        launch_reduce_kernel!(
            unit_composition_kernel,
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
    use crate::kernels::testing::{BufferLaunch, UnboundLaunch, launch_unbound, swept_problems};
    use cubek_microkernel::reduce::ReduceOperation;
    use cubek_std::devices;
    use std::sync::Arc;

    prepares_more_row_axes_than_the_grid_holds!(UnitDirectReduceRoutine);
    prepares_lacking_every_feature!(UnitDirectReduceRoutine);
    names_its_setting!(UnitDirectReduceRoutine, "default planes=4");
    estimates_its_microkernel!(UnitDirectReduceRoutine, ReduceRoutineProblem::work_item);

    fn prepares_every_problem(hw: &Hardware) {
        for problem in swept_problems() {
            let prepared = UnitDirectReduceRoutine::prepare_first_served(hw, &problem);
            assert!(prepared.is_ok(), "{problem:?}: {prepared:?}");
        }
    }

    on_each_device!(the_unit_routine, prepares_every_problem);

    #[test]
    fn prepares_on_a_narrow_cube_device() {
        let mut hw = devices::wgpu_no_subgroups();
        Arc::make_mut(&mut hw.properties)
            .hardware
            .max_units_per_cube = 64;
        Arc::make_mut(&mut hw.properties).hardware.max_cube_dim.0 = 64;
        let problem = ReduceRoutineProblem::dense(&[16, 256], 1, ReduceOperation::Sum);
        assert!(UnitDirectReduceRoutine::prepare_first_served(&hw, &problem).is_ok());
    }

    fn compiles_what_another_shape_compiles(shape: &[usize], other: &[usize], axis: usize) {
        const LANE_COUNT: usize = 4;
        let hw = devices::m2_pro();
        let [problem, other] = [shape, other]
            .map(|shape| ReduceRoutineProblem::dense(shape, axis, ReduceOperation::ArgMax));
        let settings = UnitDirectReduceRoutine::settings(&hw)[0];
        let microkernel =
            UnitDirectReduceMicrokernel::best(&hw, &other.work_item(), &settings.microkernel)
                .expect("the unit microkernel runs everywhere");
        let (partitioning, _) =
            ReducePlanner::plan_unit_launch(&hw, &other, LANE_COUNT, settings.plane_count)
                .expect("the unit launch fits an M2 Pro");
        let (blueprint, _) = UnitDirectReduceRoutine::prepare(&hw, &problem, &settings)
            .expect("the unit routine runs everywhere");
        assert_eq!(
            (
                blueprint.microkernel,
                blueprint.lane_count,
                problem.kernel(&blueprint.partitioning)
            ),
            (microkernel, LANE_COUNT, other.kernel(&partitioning))
        );
    }

    #[test]
    fn rows_along_the_contiguous_dim_compile_one_kernel_for_every_shape() {
        compiles_what_another_shape_compiles(&[2, 5, 300], &[3, 7, 308], 2);
    }

    #[test]
    fn rows_across_the_contiguous_dim_compile_one_kernel_for_every_shape() {
        compiles_what_another_shape_compiles(&[2, 5, 300], &[4, 9, 308], 1);
    }

    const LAUNCH: BufferLaunch = ReduceExecutor::execute_first_served::<UnitDirectReduceRoutine>;
    const UNBOUND: UnboundLaunch = launch_unbound::<UnitDirectReduceRoutine>;

    reduces_each_dim!(LAUNCH, UNBOUND);
    reduces_more_row_axes_than_the_grid_has!(LAUNCH);
    reduces_with_indices!(LAUNCH);
}
