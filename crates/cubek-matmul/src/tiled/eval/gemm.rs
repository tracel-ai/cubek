//! The tiled half of the `gemm` catalogue: the same problems as the multi-level
//! entries, so the two architectures are compared on one table.

use cubek_test_utils::CatalogEntry;

use crate::{
    MatmulRoutineSettings, MatmulStrategy,
    kernels::{CubeStagedMatmulRoutineSettings, UnitRegistersMatmulRoutineSettings},
};

pub fn strategies() -> Vec<CatalogEntry<MatmulStrategy>> {
    vec![
        CatalogEntry::new(
            "cpu_gemm",
            "CpuGemm (tile-DSL CPU)",
            MatmulRoutineSettings::UnitRegisters(UnitRegistersMatmulRoutineSettings::DEFAULT)
                .into(),
        ),
        CatalogEntry::new(
            "cmma",
            "Cmma (tile-DSL)",
            MatmulRoutineSettings::CubeStaged(CubeStagedMatmulRoutineSettings::DEFAULT).into(),
        ),
    ]
}
