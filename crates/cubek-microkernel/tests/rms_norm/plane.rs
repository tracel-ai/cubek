//! The plane RMS norm microkernel alone: one plane holds its row in its lanes' registers.

use crate::launch::rms_norm::RmsNormSettings;
use crate::launch::{Lines, RowBatch};
use cubek_microkernel::rms_norm::plane::{
    PlaneRmsNormMicrokernel, PlaneRmsNormMicrokernelSettings,
};
use cubek_std::Hardware;
use cubek_std::microkernel::Microkernel;
use cubek_test_utils::ScopeChecker;

use crate::rms_norm::{F32, RmsNorm, RmsNormCase};

/// A plane normalizes every row as the host does, at each of its settings.
#[test]
fn a_plane_normalizes_every_row_like_the_host() {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    let settings = PlaneRmsNormMicrokernel::settings(&hw)
        .into_iter()
        .map(RmsNormSettings::Plane);
    RmsNorm { hw }.check(RmsNormCase::every_shape(settings));
}

/// A row a value a line, its lanes' shares far past what their walk unrolls, normalizes as the
/// host does, each lane walking its share in a loop.
#[test]
fn a_plane_normalizes_a_long_row_a_value_a_line() {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    let case = RmsNormCase {
        element: F32,
        batch: RowBatch {
            rows: 1,
            dim: 262144,
        },
        settings: RmsNormSettings::Plane(PlaneRmsNormMicrokernelSettings),
        planned: Lines::One,
        bound: Lines::One,
    };
    RmsNorm { hw }.check([case]);
}
