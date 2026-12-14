//! The cube groups RMS norm microkernel alone: a group of a cube's units shares one row.

use crate::launch::rms_norm::RmsNormSettings;
use crate::launch::{Lines, RowBatch};
use cubek_microkernel::rms_norm::cube::{
    CubeGroupsRmsNormMicrokernel, CubeGroupsRmsNormMicrokernelSettings,
};
use cubek_std::microkernel::Microkernel;
use cubek_std::{Hardware, devices};
use cubek_test_utils::ScopeChecker;

use crate::rms_norm::{F32, RmsNorm, RmsNormCase};

/// A group normalizes every row as the host does, at each of its settings, a cube holding one
/// group or two side by side.
#[test]
fn a_group_normalizes_every_row_like_the_host() {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    let settings = CubeGroupsRmsNormMicrokernel::settings(&hw)
        .into_iter()
        .flat_map(|group| [1, 2].map(|groups| RmsNormSettings::CubeGroups { group, groups }));
    RmsNorm { hw }.check(RmsNormCase::every_shape(settings));
}

/// A row longer than a cube's units hold within their unrolled walk, each unit walking its
/// longer share in a loop, normalizes as the host does.
#[test]
fn a_row_past_the_unrolled_walk_normalizes_like_the_host() {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    let settings = RmsNormSettings::CubeGroups {
        group: CubeGroupsRmsNormMicrokernelSettings::DEFAULT,
        groups: 1,
    };
    let case = RmsNormCase {
        element: F32,
        batch: RowBatch {
            rows: 1,
            dim: 262144,
        },
        settings,
        planned: Lines::Widest,
        bound: Lines::Widest,
    };
    RmsNorm { hw }.check([case]);
}

/// A group picked for a device that commits to no plane width sums its partials in halves through
/// shared memory, and normalizes every row as the host does on the device the test runs on.
#[test]
fn a_group_summing_in_halves_normalizes_every_row_like_the_host() {
    let hw = devices::wgpu_no_subgroups();
    let settings = [1, 2].map(|groups| RmsNormSettings::CubeGroups {
        group: CubeGroupsRmsNormMicrokernelSettings::DEFAULT,
        groups,
    });
    RmsNorm { hw }.check(RmsNormCase::every_shape(settings));
}
