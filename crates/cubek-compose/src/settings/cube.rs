//! Cube-scope composition settings ([`CubeCompositionSettings`]).

use core::num::NonZeroUsize;

use cubecl::tile::Scratch;
use cubecl::tile::space::{ComputeScope, CubeOrder};
use cubecl::tile::stage::Pipelining;
use cubek_microkernel::matmul::cube::CubeStagedStore;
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
    /// Planes set aside exclusively to fill shared-memory stages.
    pub filling_planes_count: u32,
    /// Planes cooperating along the reduction dimension within one output tile.
    pub planes_along_k_count: u32,
    /// Scratch window used when fragments bounce through shared memory on drain.
    pub scratch: Scratch,
    /// Execution scope holding each plane-level matrix tile.
    pub holder: ComputeScope,
    /// Mechanism storing each cube's finished output box.
    pub store: CubeStagedStore,
    /// Dispatch order of cubes across the output grid.
    pub cube_order: CubeOrder,
    /// When `true`, lowers a whole-row contraction to
    /// [`CubeShuffleMatmulMicrokernel`](cubek_microkernel::matmul::cube::CubeShuffleMatmulMicrokernel)
    /// instead of
    /// [`CubeStagedMatmulMicrokernel`](cubek_microkernel::matmul::cube::CubeStagedMatmulMicrokernel).
    pub use_shuffle: bool,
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
    /// Baseline cube-scope configuration with eight compute planes, single-stage swizzled tiles,
    /// and direct fragment stores.
    pub const DEFAULT: Self = Self {
        stage_layout: StageLayout::SwizzledBlocks,
        pipelining: Pipelining::SINGLE,
        planes_per_cube_count: 8,
        reduction_unroll_count: 1,
        filling_planes_count: 0,
        planes_along_k_count: 1,
        scratch: Scratch::OneTile,
        holder: ComputeScope::Plane,
        store: CubeStagedStore::Fragments,
        cube_order: CubeOrder::RowMajor,
        use_shuffle: false,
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
