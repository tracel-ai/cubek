//! Launches one routine at one of its settings, on the device it was listed for
//! ([`ReduceSettingLauncher`]).

use crate::kernels::{
    HypercubeAtomicReduceRoutine, ReduceBlueprint, ReduceKey, ReduceRoutine, ReduceRoutineProblem,
    ReduceTensors, ReduceTileLaunch, launch_zeroed_atomic, launch_zeroed_atomic_unbound,
};
use core::marker::PhantomData;
use cubecl::prelude::{LaunchArg, TensorBinding};
use cubecl::tile::Geometry;
use cubecl::tile::launch::{Decline, TileOperand, Unbound};
use cubek_std::Hardware;
use cubek_std::microkernel::KernelEstimate;
use cubek_std::routine::{EstimatedProblem, Grid, Routine};

/// Launches one routine at one of its settings, on the device it was listed for: what a
/// [`ReduceCandidate`](crate::kernels::ReduceCandidate) holds.
#[derive(Debug, Clone)]
pub(crate) struct ReduceSettingLauncher<R: Routine> {
    routine: PhantomData<R>,
    settings: R::Settings,
    /// The routine's prefix and its setting: what a tuning cache names it by.
    name: String,
    hw: Hardware,
}

impl<R, M> ReduceSettingLauncher<R>
where
    R: ReduceRoutine<M> + Routine<Microkernel = M>,
    R::Settings: core::fmt::Display,
{
    /// Every setting `R` lists on `hw`, each named by the routine's prefix and its setting.
    pub(crate) fn list(hw: &Hardware) -> Vec<Self> {
        R::settings(hw)
            .into_iter()
            .map(|settings| Self {
                routine: PhantomData,
                name: format!("{} {settings}", R::NAME),
                settings,
                hw: hw.clone(),
            })
            .collect()
    }
}

impl<R, M> ReduceSettingLauncher<R>
where
    R: ReduceRoutine<M> + Routine<Microkernel = M>,
{
    /// The routine's prefix and its setting, which a tuning cache is keyed by.
    pub(crate) fn name(&self) -> &String {
        &self.name
    }

    /// `tensors` reduced at this setting.
    ///
    /// # Errors
    ///
    /// Why the routine cannot run the problem at its setting.
    pub(crate) fn launch(&self, tensors: &ReduceTensors) -> Result<(), Decline> {
        let (blueprint, grid) = R::prepare(&self.hw, tensors.problem(), &self.settings)?;
        R::launch(tensors, blueprint, grid)
    }

    /// The launch this setting prepares for the problem `key` describes, or `None` where the
    /// routine declines it on this device.
    pub(crate) fn prepared(&self, key: &ReduceKey) -> Option<(ReduceBlueprint<M>, Grid)> {
        R::prepare(&self.hw, &ReduceRoutineProblem::from(key), &self.settings).ok()
    }

    /// The estimate of the launch this setting prepares for the problem `key` describes, its
    /// demand the problem's, or `None` where the routine declines it on this device.
    pub(crate) fn estimate(&self, key: &ReduceKey) -> Option<KernelEstimate>
    where
        R: Routine<Problem = ReduceRoutineProblem>,
    {
        let problem = ReduceRoutineProblem::from(key);
        let (blueprint, grid) = R::prepare(&self.hw, &problem, &self.settings).ok()?;
        let mut estimate = KernelEstimate::from(&grid);
        R::estimate(&problem, &blueprint, &grid, &mut estimate);
        estimate.demand = Some(problem.demand());
        Some(estimate)
    }

    /// `tensors`, whose input the caller binds, reduced at this setting
    /// ([`ReduceRoutine::launch_unbound`]).
    ///
    /// # Errors
    ///
    /// Why the routine cannot run the problem at its setting, its reading the caller's input
    /// included.
    pub(crate) fn launch_unbound<I: TileOperand>(
        &self,
        tensors: &ReduceTensors<Geometry>,
        input: impl FnOnce(Unbound) -> <I::Arg as LaunchArg>::RuntimeArg,
    ) -> Result<(), Decline> {
        let (blueprint, grid) = R::prepare(&self.hw, tensors.problem(), &self.settings)?;
        R::launch_unbound::<I>(tensors, blueprint, grid, input)
    }

    /// Prepare a [`ReduceTileLaunch`] with a pre-bound input buffer and an unbound destination
    /// output at this setting.
    pub(crate) fn prepare_tile_for_sink(
        &self,
        tensors: &ReduceTensors<TensorBinding, Geometry>,
    ) -> Result<ReduceTileLaunch<R, M>, Decline> {
        let (blueprint, grid) = R::prepare(&self.hw, tensors.problem(), &self.settings)?;
        ReduceTileLaunch::for_sink(tensors, blueprint, grid)
    }

    /// Prepare a [`ReduceTileLaunch`] with both a caller-bound input and a caller-bound
    /// destination output at this setting.
    pub(crate) fn prepare_tile_unbound_io(
        &self,
        tensors: &ReduceTensors<Geometry, Geometry>,
    ) -> Result<ReduceTileLaunch<R, M>, Decline> {
        let (blueprint, grid) = R::prepare(&self.hw, tensors.problem(), &self.settings)?;
        ReduceTileLaunch::unbound_io(tensors, blueprint, grid)
    }
}

impl ReduceSettingLauncher<HypercubeAtomicReduceRoutine> {
    /// `tensors` summed at this setting into their output, which the zeroing sets first. Both
    /// routines prepare before either launches.
    ///
    /// # Errors
    ///
    /// Why the routine or the zeroing cannot run the problem at its setting.
    pub(crate) fn launch_zeroed(&self, tensors: &ReduceTensors) -> Result<(), Decline> {
        HypercubeAtomicReduceRoutine::prepare(&self.hw, tensors.problem(), &self.settings)
            .and_then(|prepared| launch_zeroed_atomic(&self.hw, tensors, prepared))
    }

    /// [`launch_unbound`](Self::launch_unbound) after the output is zeroed, since the routine only
    /// adds into it.
    ///
    /// # Errors
    ///
    /// As [`launch_unbound`](Self::launch_unbound), and why the zeroing cannot run the problem.
    pub(crate) fn launch_zeroed_unbound<I: TileOperand>(
        &self,
        tensors: &ReduceTensors<Geometry>,
        input: impl FnOnce(Unbound) -> <I::Arg as LaunchArg>::RuntimeArg,
    ) -> Result<(), Decline> {
        let prepared =
            HypercubeAtomicReduceRoutine::prepare(&self.hw, tensors.problem(), &self.settings)?;
        launch_zeroed_atomic_unbound::<I>(&self.hw, tensors, prepared, input)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testing::{BufferScopeChecker, sum_of_long_rows};
    use crate::kernels::{CubeStagedReduceRoutine, UnitDirectReduceRoutine};
    use cubecl::tile::launch::StoredTileOperand;
    use cubek_microkernel::reduce::ReduceOperation;
    use cubek_std::devices;
    use cubek_test_utils::ScopeChecker;

    /// The first setting of the cube routine on a device that runs none of it.
    fn declining() -> ReduceSettingLauncher<CubeStagedReduceRoutine> {
        let hw = devices::lacking_every_feature(devices::m2_pro());
        ReduceSettingLauncher::list(&hw).remove(0)
    }

    /// The unit routine's first setting on an M2 Pro.
    fn unit() -> ReduceSettingLauncher<UnitDirectReduceRoutine> {
        ReduceSettingLauncher::list(&devices::m2_pro()).remove(0)
    }

    /// The atomic hypercube's first setting on an M2 Pro.
    fn atomic() -> ReduceSettingLauncher<HypercubeAtomicReduceRoutine> {
        ReduceSettingLauncher::list(&devices::m2_pro()).remove(0)
    }

    /// The key of sums of eight rows of 16 values.
    fn key_of_eight_rows() -> ReduceKey {
        ReduceKey::from(&ReduceRoutineProblem::dense(
            &[8, 16],
            1,
            ReduceOperation::Sum,
        ))
    }

    #[test]
    fn every_setting_of_a_routine_is_listed() {
        let hw = devices::m2_pro();
        let settings: Vec<_> = ReduceSettingLauncher::<UnitDirectReduceRoutine>::list(&hw)
            .into_iter()
            .map(|listed| listed.settings)
            .collect();
        assert_eq!(settings, UnitDirectReduceRoutine::settings(&hw));
    }

    #[test]
    fn a_setting_is_named_by_its_routine_and_setting() {
        let settings = UnitDirectReduceRoutine::settings(&devices::m2_pro())[0];
        assert_eq!(unit().name(), &format!("unit-direct-reduce {settings}"));
    }

    #[test]
    fn a_settings_blueprint_is_the_one_it_prepares_for_the_keys_problem() {
        let key = key_of_eight_rows();
        let hw = devices::m2_pro();
        let (prepared, _) = UnitDirectReduceRoutine::prepare(
            &hw,
            &ReduceRoutineProblem::from(&key),
            &UnitDirectReduceRoutine::settings(&hw)[0],
        )
        .expect("the unit routine serves every problem");
        assert_eq!(
            unit().prepared(&key).map(|(blueprint, _)| blueprint),
            Some(prepared)
        );
    }

    #[test]
    fn a_setting_that_declines_the_key_prepares_nothing() {
        assert!(declining().prepared(&key_of_eight_rows()).is_none());
    }

    #[test]
    fn a_setting_that_declines_the_tensors_does_not_launch() {
        let tensors = ReduceTensors::zeros(&[4, 8], 1, ReduceOperation::Sum);
        assert!(declining().launch(&tensors).is_err());
    }

    #[test]
    fn a_setting_that_declines_an_unbound_input_does_not_ask_for_it() {
        let tensors = ReduceTensors::unbound_zeros(&[4, 8], 1, ReduceOperation::Sum);
        let launched = declining().launch_unbound::<StoredTileOperand>(&tensors, |_| {
            unreachable!("a declined setting binds no input")
        });
        assert!(launched.is_err());
    }

    #[test]
    fn an_atomic_setting_does_not_launch_a_max() {
        let tensors = ReduceTensors::zeros(&[4, 8], 1, ReduceOperation::Max);
        assert!(atomic().launch_zeroed(&tensors).is_err());
    }

    #[test]
    fn an_atomic_setting_does_not_ask_for_a_maxs_unbound_input() {
        let tensors = ReduceTensors::unbound_zeros(&[4, 8], 1, ReduceOperation::Max);
        let launched = atomic().launch_zeroed_unbound::<StoredTileOperand>(&tensors, |_| {
            unreachable!("a declined setting binds no input")
        });
        assert!(launched.is_err());
    }

    #[test]
    fn a_setting_that_prepares_the_tensors_reduces_them() {
        BufferScopeChecker::new(|hw, tensors| {
            ReduceSettingLauncher::<UnitDirectReduceRoutine>::list(hw)
                .remove(0)
                .launch(tensors)
        })
        .check([sum_of_long_rows()]);
    }

    #[test]
    fn an_atomic_setting_sums_into_an_output_it_zeroes() {
        BufferScopeChecker::new(|hw, tensors| {
            ReduceSettingLauncher::<HypercubeAtomicReduceRoutine>::list(hw)
                .remove(0)
                .launch_zeroed(tensors)
        })
        .check([sum_of_long_rows()]);
    }
}
