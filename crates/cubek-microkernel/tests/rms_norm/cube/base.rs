//! The cube RMS norm microkernel alone: a cube's planes each hold a run of one row, their sums met
//! through shared memory.

use crate::launch::rms_norm::RmsNormSettings;
use crate::launch::{Lines, RowBatch};
use cubek_microkernel::rms_norm::cube::{CubeRmsNormMicrokernel, CubeRmsNormMicrokernelSettings};
use cubek_std::Hardware;
use cubek_std::microkernel::Microkernel;
use cubek_test_utils::ScopeChecker;

use crate::rms_norm::{F32, RmsNorm, RmsNormCase};

/// A cube normalizes every row as the host does, at each of its settings.
#[test]
fn a_cube_normalizes_every_row_like_the_host() {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    let settings = CubeRmsNormMicrokernel::settings(&hw)
        .into_iter()
        .map(RmsNormSettings::Cube);
    RmsNorm { hw }.check(RmsNormCase::every_shape(settings));
}

/// A row a value a line, each plane's lanes holding shares far past what their walk unrolls,
/// normalizes as the host does, each lane walking its share in a loop.
#[test]
fn a_cube_normalizes_a_long_row_a_value_a_line() {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    let case = RmsNormCase {
        element: F32,
        batch: RowBatch {
            rows: 1,
            dim: 262144,
        },
        settings: RmsNormSettings::Cube(CubeRmsNormMicrokernelSettings::DEFAULT),
        planned: Lines::One,
        bound: Lines::One,
    };
    RmsNorm { hw }.check([case]);
}
