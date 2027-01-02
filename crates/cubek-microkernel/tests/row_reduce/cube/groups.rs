//! Component tests for [`CubeGroupsRowReduceMicrokernel`].

use crate::launch::row_reduce::RowReduceSettings;
use crate::row_reduce::{
    RowReduceCase, RowReduceChecker, assert_amax_ignores_non_finite_and_overhang,
    assert_amax_overhang_masks_nonzero_on_zero_epilogue,
};
use cubek_microkernel::row_reduce::cube::{
    CubeGroupsRowReduceMicrokernel, CubeGroupsRowReduceMicrokernelSettings,
};
use cubek_std::Hardware;
use cubek_std::microkernel::Microkernel;
use cubek_test_utils::ScopeChecker;

#[test]
fn a_cube_of_groups_row_reduces_every_row_like_the_host() {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    let settings = CubeGroupsRowReduceMicrokernel::settings(&hw)
        .into_iter()
        .flat_map(|group| {
            [1, 4].map(move |group_count| RowReduceSettings::CubeGroups { group, group_count })
        });
    RowReduceChecker { hw }.check(RowReduceCase::every_shape(settings));
}

#[test]
fn a_cube_of_groups_row_reduces_two_inputs_side_output_and_amax() {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    let settings = [1, 4].map(|group_count| RowReduceSettings::CubeGroups {
        group: CubeGroupsRowReduceMicrokernelSettings::DEFAULT,
        group_count,
    });
    RowReduceChecker { hw }.check(RowReduceCase::generalized_cases(settings));
}

#[test]
fn a_cube_of_groups_row_amax_ignores_non_finite_and_overhanging_rows() {
    for group_count in [1, 4] {
        assert_amax_ignores_non_finite_and_overhang(RowReduceSettings::CubeGroups {
            group: CubeGroupsRowReduceMicrokernelSettings::DEFAULT,
            group_count,
        });
    }
}

#[test]
fn a_cube_of_groups_row_amax_masks_nonzero_on_zero_overhanging_rows() {
    assert_amax_overhang_masks_nonzero_on_zero_epilogue(RowReduceSettings::CubeGroups {
        group: CubeGroupsRowReduceMicrokernelSettings::DEFAULT,
        group_count: 4,
    });
}

#[test]
fn a_cube_of_groups_row_reduces_two_pass_and_mixed_output_programs() {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    let settings = [1, 4].map(|group_count| RowReduceSettings::CubeGroups {
        group: CubeGroupsRowReduceMicrokernelSettings::DEFAULT,
        group_count,
    });
    RowReduceChecker { hw }.check(RowReduceCase::two_pass_and_mixed_cases(settings));
}
