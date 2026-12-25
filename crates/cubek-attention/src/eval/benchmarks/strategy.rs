use cubek_test_utils::CatalogEntry;

use crate::{AttentionKernel, AttentionStrategy};

pub fn strategies() -> Vec<CatalogEntry<AttentionStrategy>> {
    vec![
        CatalogEntry::new("heuristic", "Heuristic", AttentionStrategy::Heuristic),
        CatalogEntry::new(
            "unit",
            "Unit",
            AttentionStrategy::Specific(AttentionKernel::Unit),
        ),
        CatalogEntry::new(
            "cube_staged",
            "CubeStaged",
            AttentionStrategy::Specific(AttentionKernel::CubeStaged),
        ),
        CatalogEntry::new(
            "cube_staged_integer",
            "CubeStagedInteger",
            AttentionStrategy::Specific(AttentionKernel::CubeStagedInteger),
        ),
        CatalogEntry::new(
            "cube_staged_registers",
            "CubeStagedRegisters",
            AttentionStrategy::Specific(AttentionKernel::CubeStagedRegisters),
        ),
        CatalogEntry::new(
            "cube_shuffle",
            "CubeShuffle",
            AttentionStrategy::Specific(AttentionKernel::CubeShuffle),
        ),
        CatalogEntry::new(
            "hypercube_last_arrival_shuffle",
            "HypercubeLastArrivalShuffle",
            AttentionStrategy::Specific(AttentionKernel::HypercubeLastArrivalShuffle),
        ),
        CatalogEntry::new(
            "hypercube_shuffle_partial",
            "HypercubeShufflePartial",
            AttentionStrategy::Specific(AttentionKernel::HypercubeShufflePartial),
        ),
    ]
}
