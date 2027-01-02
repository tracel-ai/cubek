//! Component tests for [`CubeRowReduceMicrokernel`].

use crate::launch::row_reduce::RowReduceSettings;
use crate::row_reduce::{
    RowReduceCase, RowReduceChecker, assert_amax_ignores_non_finite_and_overhang,
    assert_amax_overhang_masks_nonzero_on_zero_epilogue,
};
use cubek_microkernel::row_reduce::cube::{
    CubeRowReduceMicrokernel, CubeRowReduceMicrokernelSettings,
};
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

#[test]
fn a_cube_row_reduces_two_inputs_side_output_and_amax() {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    let settings = [RowReduceSettings::Cube(
        CubeRowReduceMicrokernelSettings::DEFAULT,
    )];
    RowReduceChecker { hw }.check(RowReduceCase::generalized_cases(settings));
}

#[test]
fn a_cube_row_amax_ignores_non_finite_and_overhanging_rows() {
    assert_amax_ignores_non_finite_and_overhang(RowReduceSettings::Cube(
        CubeRowReduceMicrokernelSettings::DEFAULT,
    ));
}

#[test]
fn a_cube_row_amax_masks_nonzero_on_zero_overhanging_rows() {
    assert_amax_overhang_masks_nonzero_on_zero_epilogue(RowReduceSettings::Cube(
        CubeRowReduceMicrokernelSettings::DEFAULT,
    ));
}

#[test]
fn a_cube_row_reduces_two_pass_and_mixed_output_programs() {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    let settings = [RowReduceSettings::Cube(
        CubeRowReduceMicrokernelSettings::DEFAULT,
    )];
    RowReduceChecker { hw }.check(RowReduceCase::two_pass_and_mixed_cases(settings));
}
