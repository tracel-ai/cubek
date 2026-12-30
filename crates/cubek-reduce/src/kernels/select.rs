//! Heuristic schedule selection when no autotune measurement is available ([`ReduceSelector`]).

use crate::kernels::{
    BATCH, ReduceBinder, ReduceCandidate, ReduceExecutor, ReduceKernel, ReduceRoutineProblem,
    ReduceTensors,
};
use cubecl::tile::launch::Decline;
use cubek_compose::PreparedLaunch;
use cubek_compose::settings::{HypercubeCompositionSettings, ScopeSettings};
use cubek_microkernel::reduce::ReduceCarrier;
use cubek_std::Hardware;

/// Picks and launches a composable reduce schedule by heuristic over the keyed problem and device.
pub struct ReduceSelector;

/// Outcome of inspecting one split-cube hypercube setting against the device's fill target.
enum SplitFit {
    /// Existing row boxes already fill the device, so splitting rows buys nothing.
    AlreadyFilled,
    /// Splitting yields a launch of `cubes` cubes that meets or exceeds the device fill target.
    FillsDevice,
    /// Splitting yields `cubes` cubes (`parts >= 2`), short of the fill target.
    Partial { cubes: usize },
    /// The row fits in one part, so a split schedule does not apply.
    SinglePart,
}

impl ReduceSelector {
    /// Reduces `tensors` by the first schedule in heuristic priority order on `hw` that accepts
    /// the call:
    ///
    /// 1. Unit schedule when units fill the device and each row is short enough that a unit keeps
    ///    up with a plane.
    /// 2. Plane shuffle schedule when planes fill the device.
    /// 3. Last-arrival hypercube when row boxes alone leave the device idle and splitting fills
    ///    more of it.
    /// 4. Cube staged schedule.
    /// 5. Unit schedule fallback.
    ///
    /// # Errors
    ///
    /// Any [`Decline::Broken`] from a schedule that ran or prepared (never masked by fallback),
    /// or the decline from the final unit fallback when the problem is unserved on `hw`.
    pub fn select(hw: &Hardware, tensors: &ReduceTensors) -> Result<(), Decline> {
        let keyed = tensors.problem().keyed();
        let unit = filling_the_device(hw, &keyed, ReduceKernel::Unit)?
            .filter(|(_, prepared)| unit_keeps_up(hw, &keyed, prepared.width()))
            .map(|(settings, _)| settings);
        if try_selected(hw, tensors, unit)?
            || try_selected(
                hw,
                tensors,
                filling_the_device(hw, &keyed, ReduceKernel::PlaneShuffle)?
                    .map(|(settings, _)| settings),
            )?
            || try_selected(
                hw,
                tensors,
                hypercube_filling_the_device(hw, &keyed)?.map(ScopeSettings::Hypercube),
            )?
            || try_selected(
                hw,
                tensors,
                first_served(hw, &keyed, ReduceKernel::CubeStaged)?.map(|(settings, _)| settings),
            )?
        {
            return Ok(());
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

/// Evaluates whether splitting `problem` with `prepared` on `hw` fills the device.
fn classify_split_fit(
    hw: &Hardware,
    problem: &ReduceRoutineProblem,
    prepared: &PreparedLaunch,
) -> Option<SplitFit> {
    let units = prepared.grid().launch.units_per_cube();
    let fill = hw.cubes_to_fill(units)? as usize;
    let boxes = problem.row_box_count_at_lane_count(prepared.width());
    let parts = problem
        .reduced_extent()
        .div_ceil(ReduceBinder::part_len(prepared));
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
/// Propagates any [`Decline::Broken`] from preparation.
fn hypercube_filling_the_device(
    hw: &Hardware,
    problem: &ReduceRoutineProblem,
) -> Result<Option<HypercubeCompositionSettings>, Decline> {
    let mut most_cubes = None;
    let most_lines_only = matches!(
        problem.operation.carrier(),
        ReduceCarrier::TopK { .. } | ReduceCarrier::TopValues { .. }
    );
    let settings = ReduceCandidate::settings_for(hw, ReduceKernel::HypercubeLastArrival)
        .into_iter()
        .filter_map(|scope| match scope {
            ScopeSettings::Hypercube(hc) => Some(hc),
            _ => None,
        })
        .filter(|hc| {
            !most_lines_only || hc.unit_line_count == ReduceCandidate::HYPERCUBE_UNIT_LINE_COUNTS[0]
        });
    for hc in settings {
        let prepared = match PreparedLaunch::prepare_composable_with_workspace(
            hw,
            problem,
            &ScopeSettings::Hypercube(hc),
            problem.workspace_policy(),
        ) {
            Ok(prepared) => prepared,
            Err(broken @ Decline::Broken { .. }) => return Err(broken),
            Err(_) => continue,
        };
        match classify_split_fit(hw, problem, &prepared) {
            None | Some(SplitFit::AlreadyFilled) => return Ok(None),
            Some(SplitFit::FillsDevice) => return Ok(Some(hc)),
            Some(SplitFit::Partial { cubes })
                if most_cubes.is_none_or(|(most, _)| cubes > most) =>
            {
                most_cubes = Some((cubes, hc));
            }
            Some(SplitFit::Partial { .. } | SplitFit::SinglePart) => {}
        }
    }
    Ok(most_cubes.map(|(_, hc)| hc))
}

/// First setting of `kernel` that prepares `problem` on `hw`, propagating [`Decline::Broken`].
fn first_served(
    hw: &Hardware,
    problem: &ReduceRoutineProblem,
    kernel: ReduceKernel,
) -> Result<Option<(ScopeSettings, PreparedLaunch)>, Decline> {
    for settings in ReduceCandidate::settings_for(hw, kernel) {
        match PreparedLaunch::prepare_composable_with_workspace(
            hw,
            problem,
            &settings,
            problem.workspace_policy(),
        ) {
            Ok(prepared) => return Ok(Some((settings, prepared))),
            Err(broken @ Decline::Broken { .. }) => return Err(broken),
            Err(_) => {}
        }
    }
    Ok(None)
}

/// [`first_served`]'s entry when its launch grid fills `hw`.
fn filling_the_device(
    hw: &Hardware,
    problem: &ReduceRoutineProblem,
    kernel: ReduceKernel,
) -> Result<Option<(ScopeSettings, PreparedLaunch)>, Decline> {
    Ok(first_served(hw, problem, kernel)?
        .filter(|(_, prepared)| hw.halvings_short_of_filling(&prepared.grid().launch) == 0))
}

/// Attempts to prepare and launch `settings` on `tensors` when present. Returns `Ok(false)` when
/// absent or on non-broken declines so the caller may fall back, and `Err(broken)` on
/// [`Decline::Broken`].
fn try_selected(
    hw: &Hardware,
    tensors: &ReduceTensors,
    settings: Option<ScopeSettings>,
) -> Result<bool, Decline> {
    let Some(settings) = settings else {
        return Ok(false);
    };
    let launch = PreparedLaunch::prepare_composable_with_workspace(
        hw,
        tensors.problem(),
        &settings,
        tensors.problem().workspace_policy(),
    )
    .and_then(|prepared| ReduceExecutor::execute_prepared(tensors, &prepared));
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
            ReduceCandidate::HYPERCUBE_UNIT_LINE_COUNTS[1]
        );
    }

    #[test]
    fn the_hypercube_takes_its_most_cubes_where_none_fills_the_device() {
        let [_, _, shortest] = ReduceCandidate::HYPERCUBE_UNIT_LINE_COUNTS;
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
            ReduceCandidate::HYPERCUBE_UNIT_LINE_COUNTS[0]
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
        let served = first_served(&hw, &problem, ReduceKernel::Unit).expect("not broken");
        assert_eq!(
            served.map(|(settings, _)| settings),
            Some(ReduceCandidate::settings_for(&hw, ReduceKernel::Unit)[0])
        );
    }

    #[test]
    fn a_routine_that_declines_every_setting_serves_none() {
        let hw = devices::lacking_every_feature(devices::m2_pro());
        let problem = ReduceRoutineProblem::dense(&[8, 300], 1, ReduceOperation::Sum);
        assert!(
            first_served(&hw, &problem, ReduceKernel::CubeStaged)
                .expect("not broken")
                .is_none()
        );
    }

    #[test]
    fn a_unit_a_row_fills_the_device_with_many_rows() {
        let hw = devices::m2_pro();
        let problem = ReduceRoutineProblem::dense(&[100_000, 8], 1, ReduceOperation::Sum);
        let filling = filling_the_device(&hw, &problem, ReduceKernel::Unit).expect("not broken");
        assert_eq!(
            filling.map(|(settings, _)| settings),
            Some(ReduceCandidate::settings_for(&hw, ReduceKernel::Unit)[0])
        );
    }

    #[test]
    fn a_unit_a_row_leaves_the_device_idle_with_few_rows() {
        let problem = ReduceRoutineProblem::dense(&[8, 300], 1, ReduceOperation::Sum);
        let filling = filling_the_device(&devices::m2_pro(), &problem, ReduceKernel::Unit)
            .expect("not broken");
        assert!(filling.is_none());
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
