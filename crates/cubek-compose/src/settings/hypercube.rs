//! Hypercube-scope composition settings ([`HypercubeCompositionSettings`]).

use cubek_std::algebra::{NanOrder, TopKOrder};

use super::CubeTopKMethod;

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
    /// Number of compute planes spawned per cooperating cube.
    pub planes_per_cube_count: u32,
    /// The most vector lines each unit reads per split part along the reduced dimension: fewer
    /// where the whole row takes fewer.
    pub unit_line_count: usize,
    /// Merge variant used when preparing a hypercube-scope reduction stage.
    pub reduce_mode: HypercubeReduceMode,
    /// Selection algorithm used for top-`k` reductions in hypercube scope.
    pub top_k_method: CubeTopKMethod,
    /// Output ordering applied by radix top-`k` selections in hypercube scope.
    pub top_k_order: TopKOrder,
    /// Total ordering convention applied to IEEE floating-point NaN inputs in radix top-`k`.
    pub top_k_nan_order: NanOrder,
}

impl HypercubeCompositionSettings {
    /// Baseline hypercube-scope configuration with four planes per cube, 32 lines per unit, and
    /// automatic merge selection.
    pub const DEFAULT: Self = Self {
        planes_per_cube_count: 4,
        unit_line_count: 32,
        reduce_mode: HypercubeReduceMode::Auto,
        top_k_method: CubeTopKMethod::Auto,
        top_k_order: TopKOrder::Score,
        top_k_nan_order: NanOrder::Highest,
    };
}

impl Default for HypercubeCompositionSettings {
    fn default() -> Self {
        Self::DEFAULT
    }
}
