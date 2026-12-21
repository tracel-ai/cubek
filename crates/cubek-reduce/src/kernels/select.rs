//! Heuristic routine selection when no autotune measurement is available ([`ReduceSelector`]).

use crate::kernels::composition::ReducePreparer;
use crate::kernels::{
    BATCH, CubeStagedReduceRoutine, HypercubeLastArrivalReduceRoutine,
    HypercubeLastArrivalReduceSettings, PlaneShuffleReduceRoutine, ReduceBlueprint, ReduceExecutor,
    ReduceKernel, ReduceRoutine, ReduceRoutineProblem, ReduceSplitExtents, ReduceTensors,
    UnitDirectReduceRoutine,
};
use cubecl::tile::launch::Decline;
use cubek_compose::StagePlan;
use cubek_microkernel::reduce::ReduceCarrier;
use cubek_std::Hardware;
use cubek_std::routine::{Grid, Routine};

/// Picks and launches a reduce routine by heuristic over the keyed problem and device.
pub struct ReduceSelector;

/// Outcome of inspecting one split-cube hypercube setting against the device's fill target.
enum SplitFit {
    /// Existing row boxes already fill the device, so splitting rows buys nothing.
    AlreadyFilled,
    /// Splitting yields a launch of `cubes` cubes that meets or exceeds the device fill target.
    FillsDevice,
    /// Splitting yields `cubes` cubes (`parts >= 2`), short of the fill target.
    Partial { cubes: usize },
    /// The row fits in one part, so a split routine does not apply.
    SinglePart,
}

impl ReduceSelector {
    /// Reduces `tensors` by the first routine in heuristic priority order on `hw` that accepts
    /// the call:
    ///
    /// 1. Unit routine when units fill the device and each row is short enough that a unit keeps
    ///    up with a plane.
    /// 2. Plane shuffle routine when planes fill the device.
    /// 3. Last-arrival hypercube when row boxes alone leave the device idle and splitting fills
    ///    more of it.
    /// 4. Cube staged routine.
    /// 5. Unit routine fallback.
    ///
    /// # Errors
    ///
    /// Any [`Decline::Broken`] from a routine that ran or prepared (never masked by fallback),
    /// or the decline from the final unit fallback when the problem is unserved on `hw`.
    pub fn select(hw: &Hardware, tensors: &ReduceTensors) -> Result<(), Decline> {
        let keyed = tensors.problem().keyed();
        if let Ok(keyed_stage) = ReducePreparer::plan_stage(hw, &keyed) {
            if let Some(served) = filling_the_device_with::<UnitDirectReduceRoutine>(
                hw,
                &keyed,
                |hw, problem, settings| {
                    UnitDirectReduceRoutine::prepare_from_stage(hw, problem, &keyed_stage, settings)
                },
            )? && unit_keeps_up(hw, &keyed, served.blueprint.lane_count)
                && try_launch::<UnitDirectReduceRoutine>(hw, tensors, &served.settings)?
            {
                return Ok(());
            }
            if let Some(served) = filling_the_device_with::<PlaneShuffleReduceRoutine>(
                hw,
                &keyed,
                |hw, problem, settings| {
                    PlaneShuffleReduceRoutine::prepare_from_stage(
                        hw,
                        problem,
                        &keyed_stage,
                        settings,
                    )
                },
            )? && try_launch::<PlaneShuffleReduceRoutine>(hw, tensors, &served.settings)?
            {
                return Ok(());
            }
            if let Some(settings) =
                hypercube_filling_the_device_from_stage(hw, &keyed, &keyed_stage)?
                && try_launch::<HypercubeLastArrivalReduceRoutine>(hw, tensors, &settings)?
            {
                return Ok(());
            }
            if let Some(served) = first_served_with::<CubeStagedReduceRoutine>(
                hw,
                &keyed,
                |hw, problem, settings| {
                    CubeStagedReduceRoutine::prepare_from_stage(hw, problem, &keyed_stage, settings)
                },
            )? && try_launch::<CubeStagedReduceRoutine>(hw, tensors, &served.settings)?
            {
                return Ok(());
            }
        }
        ReduceExecutor::execute_kernel(ReduceKernel::Unit, hw, tensors)
    }
}

/// Whether a unit reading a row alone, `lane_count` values a line, keeps up with a plane reading
/// it together.
fn unit_keeps_up(hw: &Hardware, problem: &ReduceRoutineProblem, lane_count: usize) -> bool {
    if problem.lines_along() == BATCH {
        return true;
    }
    hw.plane_dim()
        .ok()
        .is_none_or(|lanes| problem.reduced_extent().div_ceil(lane_count) <= lanes as usize)
}

/// Evaluates whether splitting `problem` with `blueprint` on `hw` fills the device.
fn classify_split_fit(
    hw: &Hardware,
    problem: &ReduceRoutineProblem,
    blueprint: &ReduceBlueprint<<HypercubeLastArrivalReduceRoutine as Routine>::Microkernel>,
) -> Option<SplitFit> {
    let units = blueprint.microkernel.part().units() as u32;
    let fill = hw.cubes_to_fill(units)? as usize;
    let boxes = problem.row_box_count_at_lane_count(blueprint.lane_count);
    let parts = ReduceSplitExtents::new(problem, &blueprint.partitioning).part_count as usize;
    if boxes >= fill {
        return Some(SplitFit::AlreadyFilled);
    }
    if parts < 2 {
        return Some(SplitFit::SinglePart);
    }
    let cubes = boxes * parts;
    match cubes >= fill {
        true => Some(SplitFit::FillsDevice),
        false => Some(SplitFit::Partial { cubes }),
    }
}

/// Picks the first last-arrival hypercube setting whose cubes fill `hw`, or the one yielding the
/// most cubes when none fills `hw`. Top-k considers only the longest parts to bound the serial
/// merge cost on the last cube.
///
/// # Errors
///
/// Propagates any [`Decline::Broken`] from `prepare`.
#[cfg(test)]
fn hypercube_filling_the_device(
    hw: &Hardware,
    problem: &ReduceRoutineProblem,
) -> Result<Option<HypercubeLastArrivalReduceSettings>, Decline> {
    if problem.workspace_capacity.is_none() {
        return Ok(None);
    }
    let stage = match ReducePreparer::plan_stage(hw, problem) {
        Ok(stage) => stage,
        Err(broken @ Decline::Broken { .. }) => return Err(broken),
        Err(_) => return Ok(None),
    };
    hypercube_filling_the_device_from_stage(hw, problem, &stage)
}

fn hypercube_filling_the_device_from_stage(
    hw: &Hardware,
    problem: &ReduceRoutineProblem,
    stage: &StagePlan,
) -> Result<Option<HypercubeLastArrivalReduceSettings>, Decline> {
    if problem.workspace_capacity.is_none() {
        return Ok(None);
    }
    let mut most_cubes = None;
    let most_lines_only = matches!(
        problem.operation.carrier(),
        ReduceCarrier::TopK { .. } | ReduceCarrier::TopValues { .. }
    );
    let settings = HypercubeLastArrivalReduceRoutine::settings(hw)
        .into_iter()
        .filter(|settings| {
            !most_lines_only
                || settings.unit_line_count
                    == HypercubeLastArrivalReduceSettings::UNIT_LINE_COUNTS[0]
        });
    for settings in settings {
        let blueprint = match HypercubeLastArrivalReduceRoutine::prepare_from_stage(
            hw, problem, stage, &settings,
        ) {
            Ok((blueprint, _)) => blueprint,
            Err(broken @ Decline::Broken { .. }) => return Err(broken),
            Err(_) => continue,
        };
        match classify_split_fit(hw, problem, &blueprint) {
            None | Some(SplitFit::AlreadyFilled) => return Ok(None),
            Some(SplitFit::FillsDevice) => return Ok(Some(settings)),
            Some(SplitFit::Partial { cubes }) => {
                update_most_cubes(&mut most_cubes, cubes, settings)
            }
            Some(SplitFit::SinglePart) => {}
        }
    }
    Ok(most_cubes.map(|(_, settings)| settings))
}

fn update_most_cubes(
    most_cubes: &mut Option<(usize, HypercubeLastArrivalReduceSettings)>,
    cubes: usize,
    settings: HypercubeLastArrivalReduceSettings,
) {
    if most_cubes.as_ref().is_none_or(|(most, _)| cubes > *most) {
        *most_cubes = Some((cubes, settings));
    }
}

/// A routine setting that prepared `problem`, along with its blueprint and launch grid.
struct ServedSetting<R: ReduceRoutine> {
    pub settings: R::Settings,
    pub blueprint: ReduceBlueprint<R::Microkernel>,
    pub grid: Grid,
}

/// First setting of `R` that prepares `problem` on `hw` using `prepare`, propagating
/// [`Decline::Broken`].
fn first_served_with<R: ReduceRoutine>(
    hw: &Hardware,
    problem: &ReduceRoutineProblem,
    mut prepare: impl FnMut(
        &Hardware,
        &ReduceRoutineProblem,
        &R::Settings,
    ) -> Result<(ReduceBlueprint<R::Microkernel>, Grid), Decline>,
) -> Result<Option<ServedSetting<R>>, Decline> {
    for settings in R::settings(hw) {
        match prepare(hw, problem, &settings) {
            Ok((blueprint, grid)) => {
                return Ok(Some(ServedSetting {
                    settings,
                    blueprint,
                    grid,
                }));
            }
            Err(broken @ Decline::Broken { .. }) => return Err(broken),
            Err(_) => {}
        }
    }
    Ok(None)
}

/// [`first_served_with`]'s entry when its launch grid fills `hw`.
fn filling_the_device_with<R: ReduceRoutine>(
    hw: &Hardware,
    problem: &ReduceRoutineProblem,
    prepare: impl FnMut(
        &Hardware,
        &ReduceRoutineProblem,
        &R::Settings,
    ) -> Result<(ReduceBlueprint<R::Microkernel>, Grid), Decline>,
) -> Result<Option<ServedSetting<R>>, Decline> {
    Ok(first_served_with::<R>(hw, problem, prepare)?
        .filter(|served| hw.halvings_short_of_filling(&served.grid.launch) == 0))
}

/// First setting of `R` that prepares `problem` on `hw`, propagating [`Decline::Broken`].
#[cfg(test)]
fn first_served<R: ReduceRoutine>(
    hw: &Hardware,
    problem: &ReduceRoutineProblem,
) -> Result<Option<ServedSetting<R>>, Decline> {
    first_served_with::<R>(hw, problem, R::prepare)
}

/// [`first_served`]'s entry when its launch grid fills `hw`.
#[cfg(test)]
fn filling_the_device<R: ReduceRoutine>(
    hw: &Hardware,
    problem: &ReduceRoutineProblem,
) -> Result<Option<ServedSetting<R>>, Decline> {
    filling_the_device_with::<R>(hw, problem, R::prepare)
}

/// Attempts to prepare and launch `R` at `settings` on `tensors`. Returns `Ok(false)` on
/// non-broken declines so the caller may fall back, and `Err(broken)` on [`Decline::Broken`].
fn try_launch<R: ReduceRoutine>(
    hw: &Hardware,
    tensors: &ReduceTensors,
    settings: &R::Settings,
) -> Result<bool, Decline> {
    let launch = R::prepare(hw, tensors.problem(), settings)
        .and_then(|(blueprint, grid)| R::launch(tensors, blueprint, grid));
    match launch {
        Ok(()) => Ok(true),
        Err(broken @ Decline::Broken { .. }) => Err(broken),
        Err(_) => Ok(false),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::ReduceWorkspaceCapacity;
    use crate::kernels::testing::{
        ReduceScopeChecker, given_too_little_scratch, sum_of_one_long_row,
    };
    use cubek_microkernel::reduce::ReduceOperation;
    use cubek_std::devices;
    use cubek_test_utils::ScopeChecker;
    use std::sync::Arc;

    #[test]
    fn a_unit_keeps_up_across_the_reduced_axis() {
        let problem = ReduceRoutineProblem::dense(&[100_000, 8], 0, ReduceOperation::Sum);
        assert!(unit_keeps_up(&devices::m2_pro(), &problem, 1));
    }

    const LANE_COUNT: usize = 4;

    #[test]
    fn a_unit_keeps_up_along_a_row_no_longer_than_a_plane() {
        let hw = devices::m2_pro();
        let lanes = hw.plane_dim().expect("an M2 Pro commits to a plane width") as usize;
        let short = ReduceRoutineProblem::dense(&[8, lanes * LANE_COUNT], 1, ReduceOperation::Sum);
        assert!(unit_keeps_up(&hw, &short, LANE_COUNT));
    }

    #[test]
    fn a_unit_falls_behind_along_a_row_longer_than_a_plane() {
        let hw = devices::m2_pro();
        let lanes = hw.plane_dim().expect("an M2 Pro commits to a plane width") as usize;
        let long =
            ReduceRoutineProblem::dense(&[8, lanes * LANE_COUNT + 1], 1, ReduceOperation::Sum);
        assert!(!unit_keeps_up(&hw, &long, LANE_COUNT));
    }

    #[test]
    fn a_unit_keeps_up_where_no_plane_routine_runs() {
        let hw = devices::lacking_every_feature(devices::m2_pro());
        let long = ReduceRoutineProblem::dense(&[8, 100_000], 1, ReduceOperation::Sum);
        assert!(unit_keeps_up(&hw, &long, 1));
    }

    fn sum_given_scratch(shape: &[usize]) -> ReduceRoutineProblem {
        ReduceRoutineProblem {
            workspace_capacity: Some(ReduceWorkspaceCapacity::UNBOUNDED),
            ..ReduceRoutineProblem::dense(shape, shape.len() - 1, ReduceOperation::Sum)
        }
    }

    const SPLIT_VALUE_COUNT: usize = 400_000;

    #[test]
    fn the_hypercube_takes_its_first_parts_that_fill_the_device() {
        let hw = devices::m2_pro();
        let problem = sum_given_scratch(&[1, SPLIT_VALUE_COUNT]);
        let settings = hypercube_filling_the_device(&hw, &problem)
            .expect("no broken decline")
            .expect("the row splits");
        assert_eq!(
            settings.unit_line_count,
            HypercubeLastArrivalReduceSettings::UNIT_LINE_COUNTS[1]
        );
    }

    #[test]
    fn the_hypercube_takes_its_most_cubes_where_none_fills_the_device() {
        let [_, _, shortest] = HypercubeLastArrivalReduceSettings::UNIT_LINE_COUNTS;
        let problem = sum_given_scratch(&[1, 8192]);
        let settings = hypercube_filling_the_device(&devices::m2_pro(), &problem)
            .expect("no broken decline")
            .expect("the row splits");
        assert_eq!(settings.unit_line_count, shortest);
    }

    #[test]
    fn a_top_k_takes_the_hypercubes_longest_parts() {
        let problem = ReduceRoutineProblem {
            operation: ReduceOperation::TopK { k: 2 },
            ..sum_given_scratch(&[1, SPLIT_VALUE_COUNT])
        };
        let settings = hypercube_filling_the_device(&devices::m2_pro(), &problem)
            .expect("no broken decline")
            .expect("the row splits");
        assert_eq!(
            settings.unit_line_count,
            HypercubeLastArrivalReduceSettings::UNIT_LINE_COUNTS[0]
        );
    }

    #[test]
    fn rows_that_fill_the_device_are_not_split() {
        let problem = sum_given_scratch(&[10_000, SPLIT_VALUE_COUNT]);
        assert_eq!(
            hypercube_filling_the_device(&devices::m2_pro(), &problem),
            Ok(None)
        );
    }

    #[test]
    fn a_row_of_one_part_is_not_split() {
        let problem = sum_given_scratch(&[1, 16]);
        assert_eq!(
            hypercube_filling_the_device(&devices::m2_pro(), &problem),
            Ok(None)
        );
    }

    #[test]
    fn no_row_is_split_on_a_device_of_unstated_width() {
        let mut hw = devices::m2_pro();
        Arc::make_mut(&mut hw.properties)
            .hardware
            .num_streaming_multiprocessors = None;
        let problem = sum_given_scratch(&[1, SPLIT_VALUE_COUNT]);
        assert_eq!(hypercube_filling_the_device(&hw, &problem), Ok(None));
    }

    #[test]
    fn the_first_setting_that_prepares_is_served() {
        let hw = devices::m2_pro();
        let problem = ReduceRoutineProblem::dense(&[8, 300], 1, ReduceOperation::Sum);
        let served = first_served::<UnitDirectReduceRoutine>(&hw, &problem).expect("not broken");
        assert_eq!(
            served.map(|served| served.settings),
            Some(UnitDirectReduceRoutine::settings(&hw)[0])
        );
    }

    #[test]
    fn a_routine_that_declines_every_setting_serves_none() {
        let hw = devices::lacking_every_feature(devices::m2_pro());
        let problem = ReduceRoutineProblem::dense(&[8, 300], 1, ReduceOperation::Sum);
        assert!(
            first_served::<CubeStagedReduceRoutine>(&hw, &problem)
                .expect("not broken")
                .is_none()
        );
    }

    #[test]
    fn a_unit_a_row_fills_the_device_with_many_rows() {
        let hw = devices::m2_pro();
        let problem = ReduceRoutineProblem::dense(&[100_000, 8], 1, ReduceOperation::Sum);
        let filling =
            filling_the_device::<UnitDirectReduceRoutine>(&hw, &problem).expect("not broken");
        assert_eq!(
            filling.map(|served| served.settings),
            Some(UnitDirectReduceRoutine::settings(&hw)[0])
        );
    }

    #[test]
    fn a_unit_a_row_leaves_the_device_idle_with_few_rows() {
        let problem = ReduceRoutineProblem::dense(&[8, 300], 1, ReduceOperation::Sum);
        let filling = filling_the_device::<UnitDirectReduceRoutine>(&devices::m2_pro(), &problem)
            .expect("not broken");
        assert!(filling.is_none());
    }

    struct BrokenRoutine;

    impl Routine for BrokenRoutine {
        type Problem = ReduceRoutineProblem;
        type Microkernel = cubek_microkernel::reduce::unit::UnitDirectReduceMicrokernel;
        type Settings = usize;
        type Blueprint = ReduceBlueprint<Self::Microkernel>;
        type Partitioning = ();

        fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
            vec![0, 1]
        }

        fn vectorize(
            _microkernel: &Self::Microkernel,
            _partitioning: &(),
            _vectorization: &mut cubecl::tile::launch::Vectorization<
                cubek_microkernel::reduce::ReduceOperand,
            >,
        ) {
        }

        fn prepare(
            _hw: &Hardware,
            _problem: &ReduceRoutineProblem,
            _settings: &Self::Settings,
        ) -> Result<(Self::Blueprint, Grid), Decline> {
            Err(Decline::Broken {
                condition: "synthetic broken invariant",
                cause: None,
            })
        }

        fn estimate(
            _problem: &ReduceRoutineProblem,
            _blueprint: &Self::Blueprint,
            _grid: &Grid,
            _estimate: &mut cubek_std::microkernel::KernelEstimate,
        ) {
        }
    }

    impl ReduceRoutine for BrokenRoutine {
        const NAME: &'static str = "broken-test";
        type Out = cubecl::tile::launch::Bound;

        fn out_arg(out: cubecl::tile::launch::Bound) -> Self::Out {
            out
        }

        fn dispatch<
            F: cubek_microkernel::reduce::ReduceCarrierFamily,
            I: cubecl::tile::launch::TileOperand,
        >(
            _problem: &ReduceRoutineProblem,
            _client: &cubecl::client::Client,
            _launcher: &cubecl::tile::Launcher,
            _binding: crate::kernels::ReduceBinding<
                <I::Arg as cubecl::prelude::LaunchArg>::RuntimeArg,
                Self::Out,
            >,
            _blueprint: ReduceBlueprint<Self::Microkernel>,
            _grid: Grid,
        ) -> Result<(), Decline> {
            unreachable!()
        }
    }

    #[test]
    fn first_served_propagates_broken_without_falling_back() {
        let hw = devices::m2_pro();
        let problem = ReduceRoutineProblem::dense(&[4, 16], 1, ReduceOperation::Sum);
        let result = first_served::<BrokenRoutine>(&hw, &problem);
        assert!(matches!(result, Err(decline) if decline.is_broken()));
    }

    #[test]
    fn try_launch_propagates_broken_without_falling_back() {
        let hw = devices::m2_pro();
        let tensors = ReduceTensors::zeros(&[4, 16], 1, ReduceOperation::Sum);
        let launch_result = try_launch::<BrokenRoutine>(&hw, &tensors, &0);
        assert!(matches!(launch_result, Err(decline) if decline.is_broken()));
    }

    #[test]
    fn a_call_given_too_little_scratch_runs_another_routine() {
        ReduceScopeChecker::buffers(|hw, tensors| {
            ReduceSelector::select(hw, &given_too_little_scratch(tensors))
        })
        .check([sum_of_one_long_row()]);
    }

    mod launched {
        use super::*;
        strategy_reduces_each_problem!(ReduceSelector::select);
    }
}
