//! The plane key gradient microkernel alone: one plane's keys, their gradient and their values' over every query.

use crate::launch::dual_contract_grad::PlaneKeyGradientLaunch;
use cubecl::tile::launch::Decline;
use cubek_microkernel::dual_contract_grad::DualContractGradWorkItem;
use cubek_microkernel::dual_contract_grad::col_grad::plane::{
    PlaneColGradMicrokernel, PlaneColGradMicrokernelSettings,
};
use cubek_std::Hardware;
use cubek_test_utils::ScopeChecker;

use crate::dual_contract_grad::{Backward, BackwardSettings};

impl BackwardSettings for PlaneColGradMicrokernelSettings {
    type Microkernel = PlaneColGradMicrokernel;
    type Launch = PlaneKeyGradientLaunch;

    fn launch(
        &self,
        hw: &Hardware,
        item: DualContractGradWorkItem,
        steps: usize,
    ) -> Result<PlaneKeyGradientLaunch, Decline> {
        PlaneKeyGradientLaunch::new(hw, item, self, steps)
    }
}

/// Every such microkernel the test device runs, at each of its settings, over one and three steps
/// of its walk, for a forward in `f16` and in `f32`, summed in `f32`.
#[test]
fn plane_key_gradient_matches_the_host() {
    let backward = Backward::<PlaneColGradMicrokernelSettings>::new(Hardware::from_client(
        &cubecl::test_device().client(),
    ));
    backward.check(backward.every_setting());
}
