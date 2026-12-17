//! Cube-scope composition settings ([`CubeCompositionSettings`]).

use core::num::NonZeroUsize;

use cubecl::tile::space::CubeOrder;
use cubecl::tile::stage::Pipelining;
use cubek_std::microkernel::StageLayout;

/// Cube-scope RMS-normalization variant selected by [`CubeCompositionSettings`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum CubeRowNormMode {
    /// Selects plane-based cube normalization when supported, falling back to unit groups.
    #[default]
    Auto,
    /// Requires plane-based cube normalization, declining when the device cannot run it.
    Plane,
    /// Selects unit-group cube normalization.
    Groups,
}

/// Tunable knobs for a cube-scope composition launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeCompositionSettings {
    /// Arrangement of staged rows across shared memory banks.
    pub stage_layout: StageLayout,
    /// Number of stages kept in flight and fragment load schedule.
    pub pipelining: Pipelining,
    /// Number of compute planes spawned per cube.
    pub planes_per_cube_count: u32,
    /// Loop unroll factor along the reduction dimension.
    pub reduction_unroll_count: u8,
    /// Dispatch order of cubes across the output grid.
    pub cube_order: CubeOrder,
    /// Variant used when preparing a cube-scope RMS-normalization stage.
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
    /// Baseline cube-scope configuration with eight compute planes and single-stage swizzled tiles.
    pub const DEFAULT: Self = Self {
        stage_layout: StageLayout::SwizzledBlocks,
        pipelining: Pipelining::SINGLE,
        planes_per_cube_count: 8,
        reduction_unroll_count: 1,
        cube_order: CubeOrder::RowMajor,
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
