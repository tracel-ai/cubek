//! The cube shuffle microkernel alone: a cube's planes take `K` in turns and meet in one accumulator.

use crate::launch::Lines;
use crate::launch::matmul::{CubeShuffleLaunch, MatmulElements, WholeRows};
use cubecl::tile::launch::Decline;
use cubek_microkernel::matmul::cube::{
    CubeShuffleMatmulMicrokernel, CubeShuffleMatmulMicrokernelSettings,
};
use cubek_std::Hardware;
use cubek_test_utils::ScopeChecker;

use crate::matmul::{Matmul, MatmulSettings};

/// The rows the product holds whole.
const ROWS: WholeRows = WholeRows(4);

impl MatmulSettings for CubeShuffleMatmulMicrokernelSettings {
    type Microkernel = CubeShuffleMatmulMicrokernel;
    type Launch = CubeShuffleLaunch;

    fn launch(
        &self,
        hw: &Hardware,
        elements: MatmulElements,
        lines: Lines,
        steps: usize,
    ) -> Result<CubeShuffleLaunch, Decline> {
        CubeShuffleLaunch::new(hw, elements, self, ROWS, lines, steps)
    }
}

/// Every cube shuffle microkernel the test device runs, at each of its settings, over one and three
/// of its steps of `K`, for `f16` and `f32` inputs summed in `f32`.
#[test]
fn cube_shuffle_matmul_matches_the_cpu() {
    let matmul = Matmul::<CubeShuffleMatmulMicrokernelSettings>::new(Hardware::from_client(
        &cubecl::test_device().client(),
    ));
    matmul.check(matmul.every_setting());
}
