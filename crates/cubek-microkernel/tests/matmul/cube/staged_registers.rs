//! The cube staged registers microkernel alone: a cube's units fill its stages and contract them in
//! their registers.

use crate::launch::Lines;
use crate::launch::matmul::{CubeStagedRegistersLaunch, MatmulElements};
use cubecl::tile::launch::Decline;
use cubecl::tile::stage::Pipelining;
use cubek_microkernel::matmul::cube::{
    CubeStagedRegistersMatmulMicrokernel, CubeStagedRegistersMatmulMicrokernelSettings,
};
use cubek_std::Hardware;
use cubek_std::microkernel::StageLayout;
use cubek_test_utils::ScopeChecker;

use crate::matmul::{F16, F32, Matmul, MatmulCase, MatmulSettings};

impl MatmulSettings for CubeStagedRegistersMatmulMicrokernelSettings {
    type Microkernel = CubeStagedRegistersMatmulMicrokernel;
    type Launch = CubeStagedRegistersLaunch;

    fn launch(
        &self,
        hw: &Hardware,
        elements: MatmulElements,
        lines: Lines,
        steps: usize,
    ) -> Result<CubeStagedRegistersLaunch, Decline> {
        CubeStagedRegistersLaunch::new(hw, elements, self, lines, steps)
    }
}

fn on_the_test_device() -> Matmul<CubeStagedRegistersMatmulMicrokernelSettings> {
    Matmul::new(Hardware::from_client(&cubecl::test_device().client()))
}

/// Every setting, over one and three stages of `K`, for `f16` and `f32` inputs summed in `f32`,
/// decoded out of their words and staged as their elements.
#[test]
fn cube_staged_registers_matmul_matches_the_cpu() {
    let matmul = on_the_test_device();
    matmul.check(matmul.every_setting());
}

/// The smallest box under every stage layout and from one to three stages in flight.
#[test]
fn every_stage_layout_and_pipelining_matches_the_cpu() {
    let layouts = [
        StageLayout::Strided,
        StageLayout::PaddedRows,
        StageLayout::Blocks,
        StageLayout::PaddedBlocks,
        StageLayout::SwizzledBlocks,
    ];
    let cases = layouts
        .into_iter()
        .flat_map(|stage_layout| {
            [Pipelining::SINGLE, Pipelining::DOUBLE, Pipelining::TRIPLE].map(|pipelining| {
                MatmulCase {
                    elements: MatmulElements {
                        input: F16,
                        sum: F32,
                        out: F32,
                    },
                    settings: CubeStagedRegistersMatmulMicrokernelSettings {
                        stage_layout,
                        pipelining,
                        ..CubeStagedRegistersMatmulMicrokernelSettings::SMALL
                    },
                    lines: Lines::Widest,
                    steps: 4,
                }
            })
        })
        .collect::<Vec<_>>();
    on_the_test_device().check(cases);
}
