//! Unit-scope composition settings ([`UnitCompositionSettings`]).

/// Tunable knobs for a unit-scope composition launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct UnitCompositionSettings {
    /// Number of units spawned per cube.
    pub units_per_cube_count: u32,
    /// Loop unroll factor along the reduction dimension.
    pub reduction_unroll_count: u8,
}
