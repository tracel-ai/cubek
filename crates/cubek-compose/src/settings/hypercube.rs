//! Hypercube-scope composition settings ([`HypercubeCompositionSettings`]).

use cubecl::tile::space::CubeOrder;

use super::CubeCompositionSettings;

/// Hypercube-scope reduction merge variant selected by [`HypercubeCompositionSettings`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum HypercubeReduceMode {
    /// Uses last-arrival merge when supported, falling back to atomic add for scalar sum.
    #[default]
    Auto,
    /// Requires last-arrival cross-cube merge, declining when cube meeting is unavailable.
    LastArrival,
    /// Requires direct atomic add into the output, declining when unsupported.
    Atomic,
}

/// Tunable knobs for a hypercube-scope composition launch splitting work across cubes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HypercubeCompositionSettings {
    /// Number of cooperating cube splits along the partitioned reduction dimension.
    pub split_count: u32,
    /// Dispatch order distributing boxes across the grid.
    pub cube_order: CubeOrder,
    /// Per-cube settings governing each cooperating cube.
    pub cube: CubeCompositionSettings,
    /// Merge variant used when preparing a hypercube-scope reduction stage.
    pub reduce_mode: HypercubeReduceMode,
}

impl HypercubeCompositionSettings {
    /// Baseline hypercube-scope configuration with four cubes per worker and default cube settings.
    pub const DEFAULT: Self = Self {
        split_count: 4,
        cube_order: CubeOrder::RowMajor,
        cube: CubeCompositionSettings::DEFAULT,
        reduce_mode: HypercubeReduceMode::Auto,
    };
}

impl Default for HypercubeCompositionSettings {
    fn default() -> Self {
        Self::DEFAULT
    }
}
