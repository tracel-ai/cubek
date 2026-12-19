//! Plane-scope composition settings ([`PlaneCompositionSettings`]).

/// Tunable knobs for a plane-scope composition launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct PlaneCompositionSettings {
    /// Number of planes spawned per cube.
    pub planes_per_cube_count: u32,
    /// Loop unroll factor along the reduction dimension.
    pub reduction_unroll_count: u8,
}

impl PlaneCompositionSettings {
    /// Baseline plane-scope configuration with four planes per cube and unit unroll.
    pub const DEFAULT: Self = Self {
        planes_per_cube_count: 4,
        reduction_unroll_count: 1,
    };
}

impl Default for PlaneCompositionSettings {
    fn default() -> Self {
        Self::DEFAULT
    }
}
