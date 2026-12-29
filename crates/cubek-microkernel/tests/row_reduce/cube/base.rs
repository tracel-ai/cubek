//! Component tests for [`CubeRowReduceMicrokernel`].

use crate::launch::row_reduce::RowReduceSettings;
use crate::row_reduce::{RowReduceCase, RowReduceChecker};
use cubek_microkernel::row_reduce::cube::CubeRowReduceMicrokernel;
use cubek_std::Hardware;
use cubek_std::microkernel::Microkernel;
use cubek_test_utils::ScopeChecker;

#[test]
fn a_cube_row_reduces_every_row_like_the_host() {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    let settings = CubeRowReduceMicrokernel::settings(&hw)
        .into_iter()
        .map(RowReduceSettings::Cube);
    RowReduceChecker { hw }.check(RowReduceCase::every_shape(settings));
}
