//! Launches one routine at one of its settings, on the device it was listed for
//! ([`ReduceSettingLauncher`]).

use crate::kernels::{
    HypercubeAtomicReduceRoutine, ReduceBlueprint, ReduceExecutor, ReduceKey, ReduceRoutine,
    ReduceRoutineProblem, ReduceTensors, UnitDirectZeroReduceRoutine,
};
use core::marker::PhantomData;
use cubecl::prelude::LaunchArg;
use cubecl::tile::Geometry;
use cubecl::tile::launch::{Decline, TileOperand, Unbound};
use cubek_std::Hardware;
use cubek_std::microkernel::{CubeStaging, KernelEstimate};
use cubek_std::routine::{EstimatedProblem, Grid, Routine};

/// The launch and analytical estimate prepared by one setting for a [`ReduceKey`].
#[derive(Debug, Clone)]
pub struct ReduceSettingPlan<M> {
    pub blueprint: ReduceBlueprint<M>,
    pub grid: Grid,
    pub estimate: KernelEstimate,
}

/// Launches one routine at one of its settings, on the device it was listed for: what a
/// [`ReduceCandidate`](crate::ReduceCandidate) holds.
#[derive(Debug, Clone)]
pub struct ReduceSettingLauncher<R: Routine> {
    routine: PhantomData<R>,
    settings: R::Settings,
    /// The routine's prefix and its setting: what a tuning cache names it by.
    name: String,
    hw: Hardware,
}

impl<R> ReduceSettingLauncher<R>
where
    R: ReduceRoutine,
    R::Settings: core::fmt::Display,
{
    /// Every setting `R` lists on `hw`, each named by the routine's prefix and its setting.
    pub fn list(hw: &Hardware) -> Vec<Self> {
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

impl<R: ReduceRoutine> ReduceSettingLauncher<R> {
    /// The routine's prefix and its setting, which a tuning cache is keyed by.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// `tensors` reduced at this setting.
    ///
    /// # Errors
    ///
    /// Why the routine cannot run the problem at its setting.
    pub fn launch(&self, tensors: &ReduceTensors) -> Result<(), Decline> {
        let (blueprint, grid) = R::prepare(&self.hw, tensors.problem(), &self.settings)?;
        R::launch(tensors, blueprint, grid)
    }

    /// The prepared blueprint, grid, and analytical estimate for `key`.
    ///
    /// # Errors
    ///
    /// Why the routine cannot run `key` on this device.
    pub fn admit(&self, key: &ReduceKey) -> Result<ReduceSettingPlan<R::Microkernel>, Decline> {
        let problem = ReduceRoutineProblem::from(key);
        let (blueprint, grid) = R::prepare(&self.hw, &problem, &self.settings)?;
        let mut estimate = KernelEstimate::from(&grid);
        R::estimate(&problem, &blueprint, &grid, &mut estimate);
        estimate.demand = Some(problem.demand());
        Ok(ReduceSettingPlan {
            blueprint,
            grid,
            estimate,
        })
    }

    /// [`admit`](Self::admit) without its reason.
    pub fn plan(&self, key: &ReduceKey) -> Option<ReduceSettingPlan<R::Microkernel>> {
        self.admit(key).ok()
    }

    /// `tensors`, whose input the caller binds, reduced at this setting.
    ///
    /// # Errors
    ///
    /// Why the routine cannot run the problem at its setting, its reading the caller's input
    /// included.
    pub fn launch_unbound<I: TileOperand>(
        &self,
        tensors: &ReduceTensors<Geometry>,
        input: impl FnOnce(Unbound) -> <I::Arg as LaunchArg>::RuntimeArg,
    ) -> Result<(), Decline> {
        let (blueprint, grid) = R::prepare(&self.hw, tensors.problem(), &self.settings)?;
        R::launch_unbound::<I>(tensors, blueprint, grid, input)
    }
}

impl ReduceSettingLauncher<HypercubeAtomicReduceRoutine> {
    /// Plans an atomic hypercube launch after verifying that its prerequisite output-zeroing
    /// routine also prepares on this device.
    ///
    /// # Errors
    ///
    /// Why the zeroing or the routine cannot run `key` on this device.
    pub fn admit_zeroed(
        &self,
        key: &ReduceKey,
    ) -> Result<ReduceSettingPlan<<HypercubeAtomicReduceRoutine as Routine>::Microkernel>, Decline>
    {
        let problem = ReduceRoutineProblem::from(key);
        let (zero_blueprint, zero_grid) =
            UnitDirectZeroReduceRoutine::prepare_first_served(&self.hw, &problem)?;
        let mut plan = self.admit(key)?;
        // Include the prerequisite zeroing launch's output writes in the combined estimate.
        let mut zero_estimate = KernelEstimate::from(&zero_grid);
        UnitDirectZeroReduceRoutine::estimate(
            &problem,
            &zero_blueprint,
            &zero_grid,
            &mut zero_estimate,
        );
        amortize_zero_writes(
            &mut plan.estimate.staging,
            zero_estimate.staging,
            zero_grid.cubes().unwrap_or(1),
            plan.grid.cubes().unwrap_or(1),
        );
        Ok(plan)
    }

    /// [`admit_zeroed`](Self::admit_zeroed) without its reason.
    pub fn plan_zeroed(
        &self,
        key: &ReduceKey,
    ) -> Option<ReduceSettingPlan<<HypercubeAtomicReduceRoutine as Routine>::Microkernel>> {
        self.admit_zeroed(key).ok()
    }

    /// `tensors` summed at this setting into their output, which the zeroing sets first. Both
    /// routines prepare before either launches.
    ///
    /// # Errors
    ///
    /// Why the routine or the zeroing cannot run the problem at its setting.
    pub fn launch_zeroed(&self, tensors: &ReduceTensors) -> Result<(), Decline> {
        let prepared =
            HypercubeAtomicReduceRoutine::prepare(&self.hw, tensors.problem(), &self.settings)?;
        ReduceExecutor::execute_zeroed_atomic(&self.hw, tensors, prepared)
    }

    /// [`launch_unbound`](Self::launch_unbound) after the output is zeroed, since the routine only
    /// adds into it.
    ///
    /// # Errors
    ///
    /// As [`launch_unbound`](Self::launch_unbound), and why the zeroing cannot run the problem.
    pub fn launch_zeroed_unbound<I: TileOperand>(
        &self,
        tensors: &ReduceTensors<Geometry>,
        input: impl FnOnce(Unbound) -> <I::Arg as LaunchArg>::RuntimeArg,
    ) -> Result<(), Decline> {
        let prepared =
            HypercubeAtomicReduceRoutine::prepare(&self.hw, tensors.problem(), &self.settings)?;
        ReduceExecutor::execute_zeroed_atomic_unbound::<I>(&self.hw, tensors, prepared, input)
    }
}

/// Scales the prerequisite zeroing launch's per-cube writes into the atomic hypercube's per-cube
/// staging frame so total estimated write bytes equal `zero_cubes * zero_cube_bytes`.
fn amortize_zero_writes(
    plan_staging: &mut Option<CubeStaging>,
    zero_staging: Option<CubeStaging>,
    zero_cube_count: u64,
    atomic_cube_count: u64,
) {
    let (Some(staging), Some(zero_staging)) = (plan_staging, zero_staging) else {
        return;
    };
    let atomic_cubes = u128::from(atomic_cube_count.max(1));
    let zero_cubes = u128::from(zero_cube_count);
    for mut stream in zero_staging.writes {
        stream.bytes = ((u128::from(stream.bytes) * zero_cubes) / atomic_cubes).max(1) as u64;
        staging.writes.push(stream);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testing::{ReduceScopeChecker, sum_of_long_rows};
    use crate::kernels::{CubeStagedReduceRoutine, UnitDirectReduceRoutine};
    use cubecl::tile::launch::StoredTileOperand;
    use cubek_microkernel::reduce::ReduceOperation;
    use cubek_std::devices;
    use cubek_test_utils::ScopeChecker;

    fn declining() -> ReduceSettingLauncher<CubeStagedReduceRoutine> {
        let hw = devices::lacking_every_feature(devices::m2_pro());
        ReduceSettingLauncher::list(&hw).remove(0)
    }

    fn unit() -> ReduceSettingLauncher<UnitDirectReduceRoutine> {
        ReduceSettingLauncher::list(&devices::m2_pro()).remove(0)
    }

    fn atomic() -> ReduceSettingLauncher<HypercubeAtomicReduceRoutine> {
        ReduceSettingLauncher::list(&devices::m2_pro()).remove(0)
    }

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
        assert_eq!(unit().name(), format!("unit-direct-reduce {settings}"));
    }

    #[test]
    fn a_settings_plan_holds_blueprint_and_populated_estimate() {
        let key = key_of_eight_rows();
        let hw = devices::m2_pro();
        let (prepared, _) = UnitDirectReduceRoutine::prepare(
            &hw,
            &ReduceRoutineProblem::from(&key),
            &UnitDirectReduceRoutine::settings(&hw)[0],
        )
        .expect("the unit routine serves every problem");
        let plan = unit().plan(&key).expect("unit serves key");
        assert_eq!(plan.blueprint, prepared);
        assert!(plan.estimate.demand.is_some());
        assert!(plan.estimate.staging.is_some());
        assert!(plan.estimate.work.is_some());
    }

    #[test]
    fn a_setting_that_declines_the_key_plans_nothing() {
        assert!(declining().plan(&key_of_eight_rows()).is_none());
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
    fn an_atomic_plan_amortizes_zeroing_writes_across_atomic_cubes() {
        let key = ReduceKey::from(&ReduceRoutineProblem::dense(
            &[512, 16384],
            1,
            ReduceOperation::Sum,
        ));
        let plan = atomic()
            .plan_zeroed(&key)
            .expect("atomic serves f32 sum on m2 pro");
        let staging = plan.estimate.staging.expect("staging populated");
        assert!(staging.writes.len() >= 2);
        let zero_write = staging.writes.last().expect("zeroing write stream present");
        let total_output_bytes = (key.row_count * size_of::<f32>()) as u64;
        let atomic_cubes = plan.grid.cubes().unwrap_or(1).max(1);
        assert!(
            zero_write.bytes <= total_output_bytes / atomic_cubes + 1,
            "zero_write={} total_output_bytes={} atomic_cubes={}",
            zero_write.bytes,
            total_output_bytes,
            atomic_cubes
        );
    }

    #[test]
    fn a_setting_that_prepares_the_tensors_reduces_them() {
        ReduceScopeChecker::buffers(|hw, tensors| {
            ReduceSettingLauncher::<UnitDirectReduceRoutine>::list(hw)
                .remove(0)
                .launch(tensors)
        })
        .check([sum_of_long_rows()]);
    }

    #[test]
    fn an_atomic_setting_sums_into_an_output_it_zeroes() {
        ReduceScopeChecker::buffers(|hw, tensors| {
            ReduceSettingLauncher::<HypercubeAtomicReduceRoutine>::list(hw)
                .remove(0)
                .launch_zeroed(tensors)
        })
        .check([sum_of_long_rows()]);
    }
}
