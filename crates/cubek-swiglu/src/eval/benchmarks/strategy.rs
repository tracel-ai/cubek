use cubek_test_utils::CatalogEntry;

/// Which SwiGLU kernel family runs a benchmark row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SwigluStrategy {
    CubeSwiglu,
    CubeStagedGated,
}

pub fn strategies() -> Vec<CatalogEntry<SwigluStrategy>> {
    vec![
        CatalogEntry::new(
            "cube_swiglu",
            "CubeSwiglu (standalone lead)",
            SwigluStrategy::CubeSwiglu,
        ),
        CatalogEntry::new(
            "cube_staged_gated",
            "CubeStagedGatedProductRoutine (lead)",
            SwigluStrategy::CubeStagedGated,
        ),
    ]
}
