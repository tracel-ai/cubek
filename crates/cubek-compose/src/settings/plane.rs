//! Plane-scope composition settings ([`PlaneCompositionSettings`]).

/// Tunable knobs for a plane-scope composition launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct PlaneCompositionSettings {
    /// Number of planes spawned per cube.
    pub planes_per_cube_count: u32,
}

impl PlaneCompositionSettings {
    /// Baseline plane-scope configuration with four planes per cube.
    pub const DEFAULT: Self = Self {
        planes_per_cube_count: 4,
    };
}

impl Default for PlaneCompositionSettings {
    fn default() -> Self {
        Self::DEFAULT
    }
}
