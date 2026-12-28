//! The tiled half of the `gemm` catalogue: the same problems as the multi-level
//! entries, so the two architectures are compared on one table.

use cubek_test_utils::CatalogEntry;

use crate::{
    MatmulKernel, MatmulRoutineSettings, MatmulStrategy,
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
        CatalogEntry::new(
            "plane_shuffle",
            "PlaneShuffle (tile-DSL)",
            MatmulKernel::PlaneShuffle.into(),
        ),
        CatalogEntry::new(
            "cube_shuffle",
            "CubeShuffle (tile-DSL)",
            MatmulKernel::CubeShuffle.into(),
        ),
        CatalogEntry::new(
            "cube_staged_filler",
            "CubeStagedFiller (tile-DSL)",
            MatmulKernel::CubeStagedFiller.into(),
        ),
        CatalogEntry::new(
            "cube_staged_tma_stored",
            "CubeStagedTmaStored (tile-DSL)",
            MatmulKernel::CubeStagedTmaStored.into(),
        ),
        CatalogEntry::new(
            "cube_staged_wgmma",
            "CubeStagedWgmma (tile-DSL)",
            MatmulKernel::CubeStagedWgmma.into(),
        ),
        CatalogEntry::new(
            "cube_staged_registers",
            "CubeStagedRegisters (tile-DSL)",
            MatmulKernel::CubeStagedRegisters.into(),
        ),
        CatalogEntry::new(
            "cube_staged_integer",
            "CubeStagedInteger (tile-DSL)",
            MatmulKernel::CubeStagedInteger.into(),
        ),
        CatalogEntry::new(
            "hypercube_last_arrival",
            "HypercubeLastArrival (tile-DSL)",
            MatmulKernel::HypercubeLastArrival.into(),
        ),
        CatalogEntry::new(
            "block_scaled_tensor_cores",
            "BlockScaledTensorCores (tile-DSL)",
            MatmulKernel::BlockScaledTensorCores.into(),
        ),
    ]
}
