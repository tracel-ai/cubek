//! The unit registers microkernel alone: each unit of a plane its own block of the output.

use crate::launch::Lines;
use crate::launch::matmul::{MatmulElements, UnitRegistersLaunch};
use cubecl::tile::launch::Decline;
use cubek_microkernel::matmul::unit::{
    UnitRegistersMatmulMicrokernel, UnitRegistersMatmulMicrokernelSettings,
};
use cubek_std::Hardware;
use cubek_test_utils::ScopeChecker;

use crate::matmul::{Matmul, MatmulSettings};

impl MatmulSettings for UnitRegistersMatmulMicrokernelSettings {
    type Microkernel = UnitRegistersMatmulMicrokernel;
    type Launch = UnitRegistersLaunch;

    fn launch(
        &self,
        hw: &Hardware,
        elements: MatmulElements,
        lines: Lines,
        steps: usize,
    ) -> Result<UnitRegistersLaunch, Decline> {
        UnitRegistersLaunch::new(hw, elements, self, lines, steps)
    }
}

/// Every unit registers microkernel the test device runs, at each of its settings, over one and
/// three of its steps of `K`, for `f16` and `f32` inputs summed in `f32`.
#[test]
fn unit_registers_matmul_matches_the_cpu() {
    let matmul = Matmul::<UnitRegistersMatmulMicrokernelSettings>::new(Hardware::from_client(
        &cubecl::test_device().client(),
    ));
    matmul.check(matmul.every_setting());
}
