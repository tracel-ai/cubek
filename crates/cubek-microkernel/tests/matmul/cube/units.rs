//! The cube units microkernel alone: a cube's units fill its stages, and each contracts its block.

use crate::launch::Lines;
use crate::launch::matmul::{CubeUnitsLaunch, CubeUnitsStorage, MatmulElements, MatmulLaunch};
use core::num::NonZeroUsize;
use cubecl::prelude::*;
use cubecl::tile::launch::Decline;
use cubek_microkernel::matmul::cube::{
    CubeUnitsMatmulMicrokernelSettings, MatmulPlaneLayout, MatmulUnitLayout,
};
use cubek_microkernel::matmul::unit::UnitRegistersMatmulMicrokernelSettings;
use cubek_std::Hardware;
use cubek_test_utils::{HostData, ScopeChecker, Written};

use crate::matmul::{F32, HostMatmul};

/// One cube over `stages` stages of `K`.
#[derive(Debug, Clone, Copy)]
struct Case {
    settings: CubeUnitsMatmulMicrokernelSettings,
    storage: CubeUnitsStorage,
    lines: Lines,
    stages: usize,
}

struct CubeUnits {
    hw: Hardware,
}

impl CubeUnits {
    fn launch_of(&self, case: &Case) -> Result<CubeUnitsLaunch, Decline> {
        let elements = MatmulElements {
            input: F32,
            sum: F32,
            out: F32,
        };
        CubeUnitsLaunch::new(
            &self.hw,
            elements,
            &case.settings,
            case.storage,
            case.lines,
            case.stages,
        )
    }
}

impl ScopeChecker for CubeUnits {
    type Case = Case;

    fn launch(&self, client: &Client, case: &Case) -> Result<Vec<Written>, Decline> {
        HostMatmul::written_by(&self.launch_of(case)?, client, -1e4)
    }

    fn reference(&self, case: &Case) -> Vec<HostData> {
        let launch = self
            .launch_of(case)
            .unwrap_or_else(|why| panic!("{case:?} launched: {why:?}"));
        vec![HostMatmul::new(launch.shape()).out()]
    }

    /// Whole numbers whose products and sums `f32` holds exactly.
    fn tolerance(&self, _case: &Case) -> f32 {
        1e-2
    }
}

/// Blocks that keep partials and one that does not, the operands stored every way the cube reads
/// them, over stages of fewer steps than a plane has units along the rows, of as many, and of a
/// number that is no power of two.
#[test]
fn cube_units_matmul_matches_the_cpu() {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    let width = hw.plane_size().unwrap_or(1) as usize;
    let columns = width.min(4);
    let wide = UnitRegistersMatmulMicrokernelSettings {
        rows: UnitRegistersMatmulMicrokernelSettings::DOUBLE_ROWS.rows,
        ..UnitRegistersMatmulMicrokernelSettings::DOUBLE_COLUMNS
    };
    let blocks = [
        UnitRegistersMatmulMicrokernelSettings::DOUBLE_ROWS,
        UnitRegistersMatmulMicrokernelSettings::DOUBLE_COLUMNS,
        wide,
    ];
    let mut cases = Vec::new();
    for block in blocks {
        for storage in [
            CubeUnitsStorage::Rows,
            CubeUnitsStorage::RhsInColumns,
            CubeUnitsStorage::Transposed,
        ] {
            for stage_step_count in [1, 3, 8] {
                cases.push(Case {
                    settings: CubeUnitsMatmulMicrokernelSettings {
                        unit: block,
                        units: MatmulUnitLayout::new(width / columns, columns),
                        planes: MatmulPlaneLayout::new(1, 2),
                        stage_step_count: NonZeroUsize::new(stage_step_count).unwrap(),
                    },
                    storage,
                    lines: Lines::Widest,
                    stages: 2,
                });
            }
        }
    }
    CubeUnits { hw }.check(cases);
}
