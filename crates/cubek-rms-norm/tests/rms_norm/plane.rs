//! Plane-scope RMS-norm candidates: a row per plane, held in its lanes' registers.

use cubek_microkernel::row_reduce::plane::PlaneRowReduceMicrokernel;
use cubek_rms_norm::kernels::RmsNormCandidate;
use cubek_std::Hardware;
use cubek_std::microkernel::Microkernel;
use cubek_test_utils::ScopeChecker;

use crate::rms_norm::{Declines, RmsNorm};

#[test]
fn plane_routine_matches_the_reference() {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    let rms_norm = RmsNorm::new(Declines::Expected(PlaneRowReduceMicrokernel::DECLINE));
    rms_norm.check(RmsNorm::cases(RmsNormCandidate::list_plane(&hw)));
}
