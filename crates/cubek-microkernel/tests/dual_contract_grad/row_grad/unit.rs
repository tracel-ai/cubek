//! The unit query gradient microkernel alone: one unit's queries, their dot products and their gradient over every key.

use crate::launch::dual_contract_grad::UnitQueryGradientLaunch;
use cubecl::tile::launch::Decline;
use cubek_microkernel::dual_contract_grad::DualContractGradWorkItem;
use cubek_microkernel::dual_contract_grad::row_grad::unit::{
    UnitRowGradMicrokernel, UnitRowGradMicrokernelSettings,
};
use cubek_std::Hardware;
use cubek_test_utils::ScopeChecker;

use crate::dual_contract_grad::{Backward, BackwardSettings};

impl BackwardSettings for UnitRowGradMicrokernelSettings {
    type Microkernel = UnitRowGradMicrokernel;
    type Launch = UnitQueryGradientLaunch;

    fn launch(
        &self,
        hw: &Hardware,
        item: DualContractGradWorkItem,
        steps: usize,
    ) -> Result<UnitQueryGradientLaunch, Decline> {
        UnitQueryGradientLaunch::new(hw, item, self, steps)
    }
}

/// Every such microkernel the test device runs, at each of its settings, over one and three steps
/// of its walk, for a forward in `f16` and in `f32`, summed in `f32`.
#[test]
fn unit_query_gradient_matches_the_host() {
    let backward = Backward::<UnitRowGradMicrokernelSettings>::new(Hardware::from_client(
        &cubecl::test_device().client(),
    ));
    backward.check(backward.every_setting());
}
