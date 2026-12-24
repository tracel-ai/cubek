//! A routine at one of its settings, whichever routine it is ([`ReduceCandidate`]).

use crate::kernels::{
    CubeStagedReduceRoutine, HypercubeAtomicReduceRoutine, HypercubeLastArrivalReduceRoutine,
    PlaneShuffleReduceRoutine, ReduceKey, ReducePrepared, ReduceRoutineBlueprint,
    ReduceSettingLauncher, ReduceSettingPlan, ReduceTensors, UnitDirectReduceRoutine,
};
use cubecl::prelude::LaunchArg;
use cubecl::tile::Geometry;
use cubecl::tile::launch::{Decline, TileOperand, Unbound};
use cubek_std::Hardware;

/// A routine at one of its settings, whichever routine it is: what a caller that measures the
/// routines identifies a candidate by, and runs again once it is found fastest, so a launch
/// outside a round, such as a fused one, runs the winner.
///
/// # Assumptions
///
/// - Those of [`Reduce`](crate::Reduce), for the tensors it launches on.
#[derive(Debug, Clone)]
pub struct ReduceCandidate {
    launcher: ReduceCandidateLauncher,
}

impl ReduceCandidate {
    /// Every setting of every routine `hw` lists, routine by routine: the unit, plane, cube,
    /// last-arrival hypercube, and atomic hypercube routines, each in the order it lists its
    /// settings.
    pub fn list(hw: &Hardware) -> Vec<Self> {
        ReduceCandidateLauncher::list(hw)
            .into_iter()
            .map(|launcher| Self { launcher })
            .collect()
    }

    /// The routine's prefix and its setting, which a tuning cache is keyed by.
    pub fn name(&self) -> &str {
        self.launcher.name()
    }

    /// Whether this candidate's routine reads and writes a [`ReduceWorkspace`]. It declines every
    /// problem given none, and every other routine ignores one, so a caller that asks first
    /// allocates and zeroes a workspace only where it is used.
    ///
    /// [`ReduceWorkspace`]: crate::ReduceWorkspace
    pub fn takes_workspace(&self) -> bool {
        self.launcher.takes_workspace()
    }

    /// `tensors` reduced at this candidate's setting.
    ///
    /// # Guarantees
    ///
    /// - The output is zeroed first where the routine only adds into it (the atomic hypercube).
    /// - Nothing is launched where the output is empty.
    ///
    /// # Errors
    ///
    /// Why the routine, or the zeroing before it, cannot run the problem at its setting, or a
    /// [`Decline::Broken`] where it breaks what it prepared.
    pub fn launch(&self, tensors: &ReduceTensors) -> Result<(), Decline> {
        self.launcher.launch(tensors)
    }

    /// The launch and analytical estimate this candidate prepares for the problem `key` describes.
    ///
    /// # Errors
    ///
    /// Why its routine declines it on the device it was listed for.
    pub fn admit(&self, key: &ReduceKey) -> Result<ReducePrepared, Decline> {
        self.launcher.admit(key)
    }

    /// [`admit`](Self::admit) without its reason.
    pub fn prepared(&self, key: &ReduceKey) -> Option<ReducePrepared> {
        self.admit(key).ok()
    }

    /// `tensors`, whose input the caller binds, reduced at this candidate's setting.
    ///
    /// # Guarantees
    ///
    /// - As [`launch`](Self::launch).
    ///
    /// # Errors
    ///
    /// Why the routine, or the zeroing before it, cannot run the problem at its setting, why it
    /// cannot read the caller's input, or a [`Decline::Broken`] where it breaks what it prepared.
    pub fn launch_unbound<I: TileOperand>(
        &self,
        tensors: &ReduceTensors<Geometry>,
        input: impl FnOnce(Unbound) -> <I::Arg as LaunchArg>::RuntimeArg,
    ) -> Result<(), Decline> {
        self.launcher.launch_unbound::<I>(tensors, input)
    }
}

/// The candidate's name: its routine's prefix and setting, which the tuning cache is keyed by.
impl core::fmt::Display for ReduceCandidate {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.launcher.name())
    }
}

/// Launches a [`ReduceCandidate`] through whichever routine it holds.
#[derive(Debug, Clone)]
struct ReduceCandidateLauncher {
    dispatch: ReduceCandidateLauncherDispatch,
}

/// The routine a [`ReduceCandidateLauncher`] launches through, one variant per routine.
#[derive(Debug, Clone)]
enum ReduceCandidateLauncherDispatch {
    UnitDirect(ReduceSettingLauncher<UnitDirectReduceRoutine>),
    PlaneShuffle(ReduceSettingLauncher<PlaneShuffleReduceRoutine>),
    CubeStaged(ReduceSettingLauncher<CubeStagedReduceRoutine>),
    HypercubeLastArrival(ReduceSettingLauncher<HypercubeLastArrivalReduceRoutine>),
    /// Run after the output is zeroed.
    HypercubeAtomic(ReduceSettingLauncher<HypercubeAtomicReduceRoutine>),
}

impl ReduceCandidateLauncher {
    fn list(hw: &Hardware) -> Vec<Self> {
        let wrap = |dispatch| Self { dispatch };
        let unit = ReduceSettingLauncher::<UnitDirectReduceRoutine>::list(hw)
            .into_iter()
            .map(ReduceCandidateLauncherDispatch::UnitDirect);
        let plane = ReduceSettingLauncher::<PlaneShuffleReduceRoutine>::list(hw)
            .into_iter()
            .map(ReduceCandidateLauncherDispatch::PlaneShuffle);
        let cube = ReduceSettingLauncher::<CubeStagedReduceRoutine>::list(hw)
            .into_iter()
            .map(ReduceCandidateLauncherDispatch::CubeStaged);
        let last_arrival = ReduceSettingLauncher::<HypercubeLastArrivalReduceRoutine>::list(hw)
            .into_iter()
            .map(ReduceCandidateLauncherDispatch::HypercubeLastArrival);
        let atomic = ReduceSettingLauncher::<HypercubeAtomicReduceRoutine>::list(hw)
            .into_iter()
            .map(ReduceCandidateLauncherDispatch::HypercubeAtomic);
        unit.chain(plane)
            .chain(cube)
            .chain(last_arrival)
            .chain(atomic)
            .map(wrap)
            .collect()
    }

    fn launch(&self, tensors: &ReduceTensors) -> Result<(), Decline> {
        if tensors.is_empty() {
            return Ok(());
        }
        match &self.dispatch {
            ReduceCandidateLauncherDispatch::UnitDirect(c) => c.launch(tensors),
            ReduceCandidateLauncherDispatch::PlaneShuffle(c) => c.launch(tensors),
            ReduceCandidateLauncherDispatch::CubeStaged(c) => c.launch(tensors),
            ReduceCandidateLauncherDispatch::HypercubeLastArrival(c) => c.launch(tensors),
            ReduceCandidateLauncherDispatch::HypercubeAtomic(c) => c.launch_zeroed(tensors),
        }
    }

    fn admit(&self, key: &ReduceKey) -> Result<ReducePrepared, Decline> {
        match &self.dispatch {
            ReduceCandidateLauncherDispatch::UnitDirect(c) => {
                prepared_from(c.admit(key), ReduceRoutineBlueprint::UnitDirect)
            }
            ReduceCandidateLauncherDispatch::PlaneShuffle(c) => {
                prepared_from(c.admit(key), ReduceRoutineBlueprint::PlaneShuffle)
            }
            ReduceCandidateLauncherDispatch::CubeStaged(c) => {
                prepared_from(c.admit(key), ReduceRoutineBlueprint::CubeStaged)
            }
            ReduceCandidateLauncherDispatch::HypercubeLastArrival(c) => {
                prepared_from(c.admit(key), ReduceRoutineBlueprint::HypercubeLastArrival)
            }
            ReduceCandidateLauncherDispatch::HypercubeAtomic(c) => {
                prepared_from(c.admit_zeroed(key), ReduceRoutineBlueprint::HypercubeAtomic)
            }
        }
    }

    fn launch_unbound<I: TileOperand>(
        &self,
        tensors: &ReduceTensors<Geometry>,
        input: impl FnOnce(Unbound) -> <I::Arg as LaunchArg>::RuntimeArg,
    ) -> Result<(), Decline> {
        if tensors.is_empty() {
            return Ok(());
        }
        match &self.dispatch {
            ReduceCandidateLauncherDispatch::UnitDirect(c) => c.launch_unbound::<I>(tensors, input),
            ReduceCandidateLauncherDispatch::PlaneShuffle(c) => {
                c.launch_unbound::<I>(tensors, input)
            }
            ReduceCandidateLauncherDispatch::CubeStaged(c) => c.launch_unbound::<I>(tensors, input),
            ReduceCandidateLauncherDispatch::HypercubeLastArrival(c) => {
                c.launch_unbound::<I>(tensors, input)
            }
            ReduceCandidateLauncherDispatch::HypercubeAtomic(c) => {
                c.launch_zeroed_unbound::<I>(tensors, input)
            }
        }
    }

    fn takes_workspace(&self) -> bool {
        match &self.dispatch {
            ReduceCandidateLauncherDispatch::HypercubeLastArrival(_) => true,
            ReduceCandidateLauncherDispatch::UnitDirect(_)
            | ReduceCandidateLauncherDispatch::PlaneShuffle(_)
            | ReduceCandidateLauncherDispatch::CubeStaged(_)
            | ReduceCandidateLauncherDispatch::HypercubeAtomic(_) => false,
        }
    }

    fn name(&self) -> &str {
        match &self.dispatch {
            ReduceCandidateLauncherDispatch::UnitDirect(c) => c.name(),
            ReduceCandidateLauncherDispatch::PlaneShuffle(c) => c.name(),
            ReduceCandidateLauncherDispatch::CubeStaged(c) => c.name(),
            ReduceCandidateLauncherDispatch::HypercubeLastArrival(c) => c.name(),
            ReduceCandidateLauncherDispatch::HypercubeAtomic(c) => c.name(),
        }
    }
}

fn prepared_from<M>(
    plan: Result<ReduceSettingPlan<M>, Decline>,
    tag: fn(crate::kernels::ReduceBlueprint<M>) -> ReduceRoutineBlueprint,
) -> Result<ReducePrepared, Decline> {
    plan.map(|plan| ReducePrepared::new(tag, plan.blueprint, plan.grid, plan.estimate))
}

#[cfg(test)]
impl From<ReduceSettingLauncher<UnitDirectReduceRoutine>> for ReduceCandidate {
    fn from(candidate: ReduceSettingLauncher<UnitDirectReduceRoutine>) -> Self {
        Self {
            launcher: ReduceCandidateLauncher {
                dispatch: ReduceCandidateLauncherDispatch::UnitDirect(candidate),
            },
        }
    }
}

#[cfg(test)]
impl From<ReduceSettingLauncher<PlaneShuffleReduceRoutine>> for ReduceCandidate {
    fn from(candidate: ReduceSettingLauncher<PlaneShuffleReduceRoutine>) -> Self {
        Self {
            launcher: ReduceCandidateLauncher {
                dispatch: ReduceCandidateLauncherDispatch::PlaneShuffle(candidate),
            },
        }
    }
}

#[cfg(test)]
impl From<ReduceSettingLauncher<CubeStagedReduceRoutine>> for ReduceCandidate {
    fn from(candidate: ReduceSettingLauncher<CubeStagedReduceRoutine>) -> Self {
        Self {
            launcher: ReduceCandidateLauncher {
                dispatch: ReduceCandidateLauncherDispatch::CubeStaged(candidate),
            },
        }
    }
}

#[cfg(test)]
impl From<ReduceSettingLauncher<HypercubeLastArrivalReduceRoutine>> for ReduceCandidate {
    fn from(candidate: ReduceSettingLauncher<HypercubeLastArrivalReduceRoutine>) -> Self {
        Self {
            launcher: ReduceCandidateLauncher {
                dispatch: ReduceCandidateLauncherDispatch::HypercubeLastArrival(candidate),
            },
        }
    }
}

#[cfg(test)]
impl From<ReduceSettingLauncher<HypercubeAtomicReduceRoutine>> for ReduceCandidate {
    fn from(candidate: ReduceSettingLauncher<HypercubeAtomicReduceRoutine>) -> Self {
        Self {
            launcher: ReduceCandidateLauncher {
                dispatch: ReduceCandidateLauncherDispatch::HypercubeAtomic(candidate),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testing::{
        ReduceScopeChecker, Reduction, bound_back, sum_of_long_rows, unbound_tensors,
    };
    use crate::kernels::{ReduceRoutine, ReduceRoutineProblem};
    use cubecl::client::Client;
    use cubecl::prelude::TensorBinding;
    use cubecl::tile::launch::{DeclineClass, StoredTileOperand};
    use cubek_microkernel::reduce::ReduceOperation;
    use cubek_std::devices::{self, DescribedCard};
    use cubek_std::routine::Routine;
    use cubek_test_utils::ScopeChecker;

    const SHAPE: [usize; 2] = [4, 8];

    fn keeps_its_name<R: ReduceRoutine>(setting: &ReduceSettingLauncher<R>)
    where
        ReduceSettingLauncher<R>: Clone,
        ReduceCandidate: From<ReduceSettingLauncher<R>>,
    {
        let named = ReduceCandidate::from(setting.clone());
        assert_eq!(named.name(), setting.name());
        assert_eq!(named.to_string(), setting.name());
    }

    #[test]
    fn every_routines_candidate_keeps_its_name() {
        let hw = devices::m2_pro();
        keeps_its_name(&ReduceSettingLauncher::<UnitDirectReduceRoutine>::list(&hw)[0]);
        keeps_its_name(&ReduceSettingLauncher::<PlaneShuffleReduceRoutine>::list(&hw)[0]);
        keeps_its_name(&ReduceSettingLauncher::<CubeStagedReduceRoutine>::list(&hw)[0]);
        keeps_its_name(&ReduceSettingLauncher::<HypercubeLastArrivalReduceRoutine>::list(&hw)[0]);
        keeps_its_name(&ReduceSettingLauncher::<HypercubeAtomicReduceRoutine>::list(&hw)[0]);
    }

    #[test]
    fn prepared_returns_launch_and_estimate_for_served_key() {
        let hw = devices::m2_pro();
        let key = ReduceKey::from(&ReduceRoutineProblem::dense(
            &[8, 64],
            1,
            ReduceOperation::Sum,
        ));
        let candidate = ReduceCandidate::list(&hw).remove(0);
        let prepared = candidate.prepared(&key).expect("unit serves key");
        assert!(prepared.estimate().demand.is_some());
        assert!(prepared.estimate().staging.is_some());
        assert!(prepared.launch().units_per_cube() > 0);
    }

    #[test]
    fn only_a_candidate_that_takes_a_workspace_needs_one_to_prepare() {
        let without = ReduceKey::from(&ReduceRoutineProblem::dense(
            &[4, 1 << 20],
            1,
            ReduceOperation::Sum,
        ));
        let with = ReduceKey {
            has_workspace: true,
            ..without.clone()
        };
        let candidates = ReduceCandidate::list(&devices::m2_pro());
        assert!(candidates.iter().any(ReduceCandidate::takes_workspace));
        for candidate in candidates {
            let needs_one =
                candidate.prepared(&with).is_some() && candidate.prepared(&without).is_none();
            assert_eq!(candidate.takes_workspace(), needs_one, "{candidate}");
        }
    }

    #[test]
    fn prepared_returns_none_for_declined_key() {
        let hw = lacking_every_feature();
        let key = ReduceKey::from(&ReduceRoutineProblem::dense(
            &[8, 64],
            1,
            ReduceOperation::Sum,
        ));
        let candidate = ReduceCandidate::from(
            ReduceSettingLauncher::<CubeStagedReduceRoutine>::list(&hw).remove(0),
        );
        assert!(candidate.prepared(&key).is_none());
    }

    /// A card without a feature a kernel needs says so, and every setting it takes says how it
    /// computes.
    #[test]
    fn a_described_card_names_what_it_refuses() {
        let key = ReduceKey::from(&ReduceRoutineProblem::dense(
            &[8, 64],
            1,
            ReduceOperation::Sum,
        ));
        for card in DescribedCard::ALL {
            for candidate in ReduceCandidate::list(&card.to_hardware()) {
                match candidate.admit(&key) {
                    Ok(prepared) => assert!(prepared.estimate().work.is_some(), "{candidate}"),
                    Err(declined) => assert!(!declined.is_broken(), "{candidate}: {declined:?}"),
                }
            }
        }
        let bare = devices::lacking_every_feature(DescribedCard::R9700.to_hardware());
        let cube = ReduceCandidate::from(
            ReduceSettingLauncher::<CubeStagedReduceRoutine>::list(&bare).remove(0),
        );
        assert_eq!(
            cube.admit(&key).map(|_| ()).map_err(|why| why.class()),
            Err(DeclineClass::DeviceLacks)
        );
    }

    #[test]
    fn empty_tensors_launch_is_a_no_op() {
        let hw = devices::lacking_every_feature(devices::m2_pro());
        let candidate = ReduceCandidate::from(
            ReduceSettingLauncher::<CubeStagedReduceRoutine>::list(&hw).remove(0),
        );
        let tensors = ReduceTensors::zeros(&[0, 8], 1, ReduceOperation::Sum);
        assert_eq!(candidate.launch(&tensors), Ok(()));
    }

    #[test]
    fn empty_tensors_launch_unbound_is_a_no_op() {
        let hw = lacking_every_feature();
        let candidate = ReduceCandidate::from(
            ReduceSettingLauncher::<CubeStagedReduceRoutine>::list(&hw).remove(0),
        );
        let tensors = ReduceTensors::unbound_zeros(&[0, 8], 1, ReduceOperation::Sum);
        let result = candidate.launch_unbound::<StoredTileOperand>(&tensors, |_| {
            unreachable!("empty tensors skip binding")
        });
        assert_eq!(result, Ok(()));
    }

    fn declines_unbound(candidate: impl Into<ReduceCandidate>) {
        let tensors = ReduceTensors::unbound_zeros(&SHAPE, 1, ReduceOperation::Sum);
        let launched = candidate
            .into()
            .launch_unbound::<StoredTileOperand>(&tensors, |_| {
                unreachable!("a declined candidate binds no input")
            });
        assert!(launched.is_err());
    }

    fn lacking_every_feature() -> Hardware {
        devices::lacking_every_feature(devices::m2_pro())
    }

    #[test]
    fn feature_gated_candidates_decline_an_unbound_input() {
        let hw = lacking_every_feature();
        declines_unbound(ReduceSettingLauncher::<PlaneShuffleReduceRoutine>::list(&hw).remove(0));
        declines_unbound(ReduceSettingLauncher::<CubeStagedReduceRoutine>::list(&hw).remove(0));
        declines_unbound(
            ReduceSettingLauncher::<HypercubeLastArrivalReduceRoutine>::list(&hw).remove(0),
        );
        declines_unbound(
            ReduceSettingLauncher::<HypercubeAtomicReduceRoutine>::list(&hw).remove(0),
        );
    }

    #[test]
    fn every_setting_of_every_routine_is_listed() {
        let hw = devices::m2_pro();
        let settings = UnitDirectReduceRoutine::settings(&hw).len()
            + PlaneShuffleReduceRoutine::settings(&hw).len()
            + CubeStagedReduceRoutine::settings(&hw).len()
            + HypercubeLastArrivalReduceRoutine::settings(&hw).len()
            + HypercubeAtomicReduceRoutine::settings(&hw).len();
        assert_eq!(ReduceCandidate::list(&hw).len(), settings);
    }

    fn launch_unbound_candidate<R>(
        client: &Client,
        input: TensorBinding,
        out: TensorBinding,
        reduction: &Reduction,
    ) -> Result<(), Decline>
    where
        R: ReduceRoutine,
        R::Settings: core::fmt::Display,
        ReduceCandidate: From<ReduceSettingLauncher<R>>,
    {
        let hw = Hardware::from_client(client);
        let tensors = unbound_tensors::<R>(client, &input, out, reduction)?;
        let candidate = ReduceCandidate::from(ReduceSettingLauncher::<R>::list(&hw).remove(0));
        candidate.launch_unbound::<StoredTileOperand>(&tensors, bound_back(input))
    }

    fn launch_candidate<R>(hw: &Hardware, tensors: &ReduceTensors) -> Result<(), Decline>
    where
        R: ReduceRoutine,
        R::Settings: core::fmt::Display,
        ReduceCandidate: From<ReduceSettingLauncher<R>>,
    {
        ReduceCandidate::from(ReduceSettingLauncher::<R>::list(hw).remove(0)).launch(tensors)
    }

    #[test]
    fn a_unit_candidate_reduces_the_input_its_caller_binds() {
        ReduceScopeChecker::unbound(launch_unbound_candidate::<UnitDirectReduceRoutine>)
            .check([sum_of_long_rows()]);
    }

    #[test]
    fn a_unit_candidate_reduces_its_buffers() {
        ReduceScopeChecker::buffers(launch_candidate::<UnitDirectReduceRoutine>)
            .check([sum_of_long_rows()]);
    }

    #[test]
    fn a_plane_candidate_reduces_the_input_its_caller_binds() {
        ReduceScopeChecker::unbound(launch_unbound_candidate::<PlaneShuffleReduceRoutine>)
            .check([sum_of_long_rows()]);
    }

    #[test]
    fn a_plane_candidate_reduces_its_buffers() {
        ReduceScopeChecker::buffers(launch_candidate::<PlaneShuffleReduceRoutine>)
            .check([sum_of_long_rows()]);
    }

    #[test]
    fn a_cube_candidate_reduces_the_input_its_caller_binds() {
        ReduceScopeChecker::unbound(launch_unbound_candidate::<CubeStagedReduceRoutine>)
            .check([sum_of_long_rows()]);
    }

    #[test]
    fn a_cube_candidate_reduces_its_buffers() {
        ReduceScopeChecker::buffers(launch_candidate::<CubeStagedReduceRoutine>)
            .check([sum_of_long_rows()]);
    }

    #[test]
    fn a_last_arrival_candidate_reduces_the_input_its_caller_binds() {
        ReduceScopeChecker::unbound(launch_unbound_candidate::<HypercubeLastArrivalReduceRoutine>)
            .check([sum_of_long_rows()]);
    }

    #[test]
    fn a_last_arrival_candidate_reduces_its_buffers() {
        ReduceScopeChecker::buffers(launch_candidate::<HypercubeLastArrivalReduceRoutine>)
            .check([sum_of_long_rows()]);
    }

    #[test]
    fn an_atomic_candidate_reduces_the_input_its_caller_binds() {
        ReduceScopeChecker::unbound(launch_unbound_candidate::<HypercubeAtomicReduceRoutine>)
            .check([sum_of_long_rows()]);
    }

    #[test]
    fn an_atomic_candidate_reduces_its_buffers() {
        ReduceScopeChecker::buffers(launch_candidate::<HypercubeAtomicReduceRoutine>)
            .check([sum_of_long_rows()]);
    }
}
