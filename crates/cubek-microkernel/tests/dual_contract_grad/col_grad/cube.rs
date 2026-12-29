//! The cube key gradient microkernel alone: one cube's keys, their gradient and their values' over every query.

use crate::launch::dual_contract_grad::CubeKeyGradientLaunch;
use cubecl::tile::launch::Decline;
use cubek_microkernel::dual_contract_grad::DualContractGradWorkItem;
use cubek_microkernel::dual_contract_grad::col_grad::cube::{
    CubeColGradMicrokernel, CubeColGradMicrokernelSettings,
};
use cubek_std::Hardware;
use cubek_test_utils::ScopeChecker;

use crate::dual_contract_grad::{Backward, BackwardSettings};

impl BackwardSettings for CubeColGradMicrokernelSettings {
    type Microkernel = CubeColGradMicrokernel;
    type Launch = CubeKeyGradientLaunch;

    fn launch(
        &self,
        hw: &Hardware,
        item: DualContractGradWorkItem,
        steps: usize,
    ) -> Result<CubeKeyGradientLaunch, Decline> {
        CubeKeyGradientLaunch::new(hw, item, self, steps)
    }
}

/// Every such microkernel the test device runs, at each of its settings, over one and three steps
/// of its walk, for a forward in `f16` and in `f32`, summed in `f32`.
#[test]
fn cube_key_gradient_matches_the_host() {
    let backward = Backward::<CubeColGradMicrokernelSettings>::new(Hardware::from_client(
        &cubecl::test_device().client(),
    ));
    backward.check(backward.every_setting());
}
