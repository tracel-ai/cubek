//! Cube-scope composition settings ([`CubeCompositionSettings`]).

use core::num::NonZeroUsize;

/// Cube-scope row-reduction variant selected by [`CubeCompositionSettings`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum CubeRowNormMode {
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
    /// Number of compute planes spawned per cube.
    pub planes_per_cube_count: u32,
    /// Loop unroll factor along the reduction dimension.
    pub reduction_unroll_count: u8,
    /// Variant used when preparing a cube-scope fused row-reduction stage.
    pub row_norm: CubeRowNormMode,
    /// Target units per group for unit-group row microkernels; uses the microkernel default when
    /// `None`.
    pub units_per_group_count: Option<NonZeroUsize>,
    /// Target lines processed per unit in a pointwise row microkernel; uses the microkernel
    /// default when `None`.
    pub lines_per_unit_count: Option<NonZeroUsize>,
    /// Output rows walked by each plane in a 2-D windowed pooling stage; defaults to 2 when `None`.
    pub rows_per_plane_count: Option<usize>,
    /// Output columns owned by each unit in a 2-D windowed pooling stage; defaults to 1 when `None`.
    pub cols_per_unit_count: Option<usize>,
}

impl CubeCompositionSettings {
    /// Baseline cube-scope configuration with eight compute planes and unit unroll.
    pub const DEFAULT: Self = Self {
        planes_per_cube_count: 8,
        reduction_unroll_count: 1,
        row_norm: CubeRowNormMode::Auto,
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
