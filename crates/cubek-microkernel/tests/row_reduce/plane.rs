//! Component tests for [`PlaneRowReduceMicrokernel`].

use crate::launch::row_reduce::RowReduceSettings;
use crate::launch::{Lines, RowBatch};
use crate::row_reduce::{
    F32, RowReduceCase, RowReduceChecker, RowReduceProgramKind,
    assert_amax_ignores_non_finite_and_overhang,
    assert_amax_overhang_masks_nonzero_on_zero_epilogue,
};
use cubek_microkernel::row_reduce::plane::{
    PlaneRowReduceMicrokernel, PlaneRowReduceMicrokernelSettings,
};
use cubek_std::Hardware;
use cubek_std::microkernel::Microkernel;
use cubek_test_utils::ScopeChecker;

#[test]
fn a_plane_row_reduces_every_row_like_the_host() {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    let settings = PlaneRowReduceMicrokernel::settings(&hw)
        .into_iter()
        .map(|plane| RowReduceSettings::Plane {
            plane,
            planes_per_cube: 1,
        });
    RowReduceChecker { hw }.check(RowReduceCase::every_shape(settings));
}

#[test]
fn a_plane_row_reduces_a_long_row_a_value_a_line() {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    let case = RowReduceCase {
        kind: RowReduceProgramKind::RmsNorm,
        element: F32,
        out_element: F32,
        batch: RowBatch {
            rows: 1,
            dim: 262_144,
        },
        settings: RowReduceSettings::Plane {
            plane: PlaneRowReduceMicrokernelSettings,
            planes_per_cube: 1,
        },
        planned: Lines::One,
        bound: Lines::One,
    };
    RowReduceChecker { hw }.check([case]);
}

#[test]
fn a_plane_row_reduces_two_inputs_side_output_and_amax() {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    let settings = [1, 4].map(|planes_per_cube| RowReduceSettings::Plane {
        plane: PlaneRowReduceMicrokernelSettings,
        planes_per_cube,
    });
    RowReduceChecker { hw }.check(RowReduceCase::generalized_cases(settings));
}

#[test]
fn a_plane_row_amax_ignores_non_finite_and_overhanging_rows() {
    assert_amax_ignores_non_finite_and_overhang(RowReduceSettings::Plane {
        plane: PlaneRowReduceMicrokernelSettings,
        planes_per_cube: 4,
    });
}

#[test]
fn a_plane_row_amax_masks_nonzero_on_zero_overhanging_rows() {
    assert_amax_overhang_masks_nonzero_on_zero_epilogue(RowReduceSettings::Plane {
        plane: PlaneRowReduceMicrokernelSettings,
        planes_per_cube: 4,
    });
}

#[test]
fn a_plane_row_reduces_two_pass_and_mixed_output_programs() {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    let settings = [1, 4].map(|planes_per_cube| RowReduceSettings::Plane {
        plane: PlaneRowReduceMicrokernelSettings,
        planes_per_cube,
    });
    RowReduceChecker { hw }.check(RowReduceCase::two_pass_and_mixed_cases(settings));
}
