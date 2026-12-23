//! Cube-scope plane-split RMS-norm candidates: one row per cube.

use cubek_microkernel::row_reduce::cube::CubeRowReduceMicrokernel;
use cubek_rms_norm::kernels::RmsNormCandidate;
use cubek_std::Hardware;
use cubek_std::microkernel::Microkernel;
use cubek_test_utils::ScopeChecker;

use crate::rms_norm::{Declines, RmsNorm};

#[test]
fn cube_routine_matches_the_reference() {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    let rms_norm = RmsNorm::new(Declines::Expected(CubeRowReduceMicrokernel::DECLINE));
    rms_norm.check(RmsNorm::cases(RmsNormCandidate::list_cube(&hw)));
}
