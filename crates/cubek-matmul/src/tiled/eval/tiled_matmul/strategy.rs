use cubek_test_utils::CatalogEntry;

use crate::{MatmulKernel, MatmulStrategy};

pub fn strategies() -> Vec<CatalogEntry<MatmulStrategy>> {
    vec![
        CatalogEntry::new("heuristic", "Heuristic", MatmulStrategy::Heuristic),
        CatalogEntry::new(
            "unit_registers",
            "UnitRegisters",
            MatmulKernel::UnitRegisters.into(),
        ),
        CatalogEntry::new(
            "plane_shuffle",
            "PlaneShuffle",
            MatmulKernel::PlaneShuffle.into(),
        ),
        CatalogEntry::new(
            "cube_shuffle",
            "CubeShuffle",
            MatmulKernel::CubeShuffle.into(),
        ),
        CatalogEntry::new("cube_staged", "CubeStaged", MatmulKernel::CubeStaged.into()),
        CatalogEntry::new(
            "cube_staged_filler",
            "CubeStagedFiller",
            MatmulKernel::CubeStagedFiller.into(),
        ),
        CatalogEntry::new(
            "cube_staged_tma_stored",
            "CubeStagedTmaStored",
            MatmulKernel::CubeStagedTmaStored.into(),
        ),
        CatalogEntry::new(
            "cube_staged_wgmma",
            "CubeStagedWgmma",
            MatmulKernel::CubeStagedWgmma.into(),
        ),
        CatalogEntry::new(
            "cube_staged_registers",
            "CubeStagedRegisters",
            MatmulKernel::CubeStagedRegisters.into(),
        ),
        CatalogEntry::new(
            "cube_staged_integer",
            "CubeStagedInteger",
            MatmulKernel::CubeStagedInteger.into(),
        ),
        CatalogEntry::new(
            "hypercube_last_arrival",
            "HypercubeLastArrival",
            MatmulKernel::HypercubeLastArrival.into(),
        ),
        CatalogEntry::new(
            "block_scaled_tensor_cores",
            "BlockScaledTensorCores",
            MatmulKernel::BlockScaledTensorCores.into(),
        ),
    ]
}
