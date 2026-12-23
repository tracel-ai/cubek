//! Cube-scope composition settings ([`CubeCompositionSettings`]) and row-reduction mode
//! ([`CubeRowReduceMode`]).

use core::num::NonZeroUsize;

/// Cube-scope fused row-reduction variant selected by [`CubeCompositionSettings`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum CubeRowReduceMode {
    /// Selects plane-based cube row reduction when supported, falling back to unit groups.
    #[default]
    Auto,
    /// Requires plane-based cube row reduction, declining when the device cannot run it.
    Plane,
    /// Selects unit-group cube row reduction.
    Groups,
}

/// Tunable knobs for a cube-scope composition launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeCompositionSettings {
    /// Number of compute planes (or unit groups) spawned per cube.
    pub planes_per_cube_count: u32,
    /// Variant used when preparing a cube-scope fused row-reduction stage.
    pub row_reduce: CubeRowReduceMode,
    /// Target units per group for unit-group row and pointwise map microkernels; uses the
    /// microkernel default when `None`.
    pub units_per_group_count: Option<NonZeroUsize>,
    /// Target lines processed per unit in a pointwise map microkernel; uses the microkernel
    /// default when `None`.
    pub lines_per_unit_count: Option<NonZeroUsize>,
    /// Output rows walked per plane for 2-D windowed reductions; uses the default when `None`.
    pub rows_per_plane_count: Option<usize>,
    /// Output columns walked per unit for 2-D windowed reductions; uses the default when `None`.
    pub cols_per_unit_count: Option<usize>,
}

impl CubeCompositionSettings {
    /// Baseline cube-scope configuration with eight compute planes and automatic row-reduction
    /// variant selection.
    pub const DEFAULT: Self = Self {
        planes_per_cube_count: 8,
        row_reduce: CubeRowReduceMode::Auto,
        units_per_group_count: None,
        lines_per_unit_count: None,
        rows_per_plane_count: None,
        cols_per_unit_count: None,
    };
}

impl Default for CubeCompositionSettings {
    fn default() -> Self {
        Self::DEFAULT
    }
}
