//! The unit key gradient microkernel alone: one unit's keys, their gradient and their values' over every query.

use crate::launch::dual_contract_grad::UnitKeyGradientLaunch;
use cubecl::tile::launch::Decline;
use cubek_microkernel::dual_contract_grad::DualContractGradWorkItem;
use cubek_microkernel::dual_contract_grad::col_grad::unit::{
    UnitColGradMicrokernel, UnitColGradMicrokernelSettings,
};
use cubek_std::Hardware;
use cubek_test_utils::ScopeChecker;

use crate::dual_contract_grad::{Backward, BackwardSettings};

impl BackwardSettings for UnitColGradMicrokernelSettings {
    type Microkernel = UnitColGradMicrokernel;
    type Launch = UnitKeyGradientLaunch;

    fn launch(
        &self,
        hw: &Hardware,
        item: DualContractGradWorkItem,
        steps: usize,
    ) -> Result<UnitKeyGradientLaunch, Decline> {
        UnitKeyGradientLaunch::new(hw, item, self, steps)
    }
}

/// Every such microkernel the test device runs, at each of its settings, over one and three steps
/// of its walk, for a forward in `f16` and in `f32`, summed in `f32`.
#[test]
fn unit_key_gradient_matches_the_host() {
    let backward = Backward::<UnitColGradMicrokernelSettings>::new(Hardware::from_client(
        &cubecl::test_device().client(),
    ));
    backward.check(backward.every_setting());
}
