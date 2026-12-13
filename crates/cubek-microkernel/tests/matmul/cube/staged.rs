//! The cube staged microkernel alone: a cube's units fill its stages, its planes contract them.

use crate::launch::Lines;
use crate::launch::matmul::{CubeStagedLaunch, MatmulElements};
use cubecl::tile::launch::Decline;
use cubek_microkernel::matmul::cube::{
    CubeStagedMatmulMicrokernel, CubeStagedMatmulMicrokernelSettings,
};
use cubek_std::Hardware;
use cubek_test_utils::ScopeChecker;

use crate::matmul::{Matmul, MatmulSettings};

impl MatmulSettings for CubeStagedMatmulMicrokernelSettings {
    type Microkernel = CubeStagedMatmulMicrokernel;
    type Launch = CubeStagedLaunch;

    fn launch(
        &self,
        hw: &Hardware,
        elements: MatmulElements,
        lines: Lines,
        steps: usize,
    ) -> Result<CubeStagedLaunch, Decline> {
        CubeStagedLaunch::new(hw, elements, self, lines, steps)
    }
}

/// Every cube staged microkernel the test device runs, at each of its settings, over one and three
/// of its stages of `K`, for `f16` and `f32` inputs summed in `f32`.
#[test]
fn cube_staged_matmul_matches_the_cpu() {
    let matmul = Matmul::<CubeStagedMatmulMicrokernelSettings>::new(Hardware::from_client(
        &cubecl::test_device().client(),
    ));
    matmul.check(matmul.every_setting());
}
