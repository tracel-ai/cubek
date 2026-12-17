use cubek_test_utils::CatalogEntry;

/// Which RMS norm routine runs a benchmark row at its lead setting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RmsNormStrategy {
    CubeGroups,
    Plane,
    Cube,
}

pub fn strategies() -> Vec<CatalogEntry<RmsNormStrategy>> {
    vec![
        CatalogEntry::new(
            "cube_groups",
            "CubeGroups (lead)",
            RmsNormStrategy::CubeGroups,
        ),
        CatalogEntry::new("plane", "Plane (lead)", RmsNormStrategy::Plane),
        CatalogEntry::new("cube", "Cube (lead)", RmsNormStrategy::Cube),
    ]
}
