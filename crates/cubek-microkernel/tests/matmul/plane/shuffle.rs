//! The plane shuffle microkernel alone: one plane's units take `K` in turns, each summing its share in registers.

use crate::launch::Lines;
use crate::launch::matmul::{MatmulElements, PlaneShuffleLaunch, WholeRows};
use cubecl::tile::launch::Decline;
use cubek_microkernel::matmul::plane::{
    PlaneShuffleMatmulMicrokernel, PlaneShuffleMatmulMicrokernelSettings,
};
use cubek_std::Hardware;
use cubek_test_utils::ScopeChecker;

use crate::matmul::{Matmul, MatmulSettings};

/// The rows the product holds whole.
const ROWS: WholeRows = WholeRows(4);

impl MatmulSettings for PlaneShuffleMatmulMicrokernelSettings {
    type Microkernel = PlaneShuffleMatmulMicrokernel;
    type Launch = PlaneShuffleLaunch;

    fn launch(
        &self,
        hw: &Hardware,
        elements: MatmulElements,
        lines: Lines,
        steps: usize,
    ) -> Result<PlaneShuffleLaunch, Decline> {
        PlaneShuffleLaunch::new(hw, elements, self, ROWS, lines, steps)
    }
}

/// Every plane shuffle microkernel the test device runs, at each of its settings, over one and
/// three of its steps of `K`, for `f16` and `f32` inputs summed in `f32`.
#[test]
fn plane_shuffle_matmul_matches_the_cpu() {
    let matmul = Matmul::<PlaneShuffleMatmulMicrokernelSettings>::new(Hardware::from_client(
        &cubecl::test_device().client(),
    ));
    matmul.check(matmul.every_setting());
}
