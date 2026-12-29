//! The cube query gradient microkernel alone: one cube's queries, their dot products and their gradient over every key.

use crate::launch::dual_contract_grad::CubeQueryGradientLaunch;
use cubecl::tile::launch::Decline;
use cubek_microkernel::dual_contract_grad::DualContractGradWorkItem;
use cubek_microkernel::dual_contract_grad::row_grad::cube::{
    CubeRowGradMicrokernel, CubeRowGradMicrokernelSettings,
};
use cubek_std::Hardware;
use cubek_test_utils::ScopeChecker;

use crate::dual_contract_grad::{Backward, BackwardSettings};

impl BackwardSettings for CubeRowGradMicrokernelSettings {
    type Microkernel = CubeRowGradMicrokernel;
    type Launch = CubeQueryGradientLaunch;

    fn launch(
        &self,
        hw: &Hardware,
        item: DualContractGradWorkItem,
        steps: usize,
    ) -> Result<CubeQueryGradientLaunch, Decline> {
        CubeQueryGradientLaunch::new(hw, item, self, steps)
    }
}

/// Every such microkernel the test device runs, at each of its settings, over one and three steps
/// of its walk, for a forward in `f16` and in `f32`, summed in `f32`.
#[test]
fn cube_query_gradient_matches_the_host() {
    let backward = Backward::<CubeRowGradMicrokernelSettings>::new(Hardware::from_client(
        &cubecl::test_device().client(),
    ));
    backward.check(backward.every_setting());
}
