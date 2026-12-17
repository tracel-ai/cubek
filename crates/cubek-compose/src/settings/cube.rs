//! Cube-scope composition settings ([`CubeCompositionSettings`]).

use cubecl::tile::Scratch;
use cubecl::tile::space::{ComputeScope, CubeOrder};
use cubecl::tile::stage::Pipelining;
use cubek_microkernel::matmul::cube::CubeStagedStore;
use cubek_std::microkernel::StageLayout;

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
    /// When `true`, lowers a whole-row contraction to [`CubeShuffleMatmulMicrokernel`] instead of
    /// [`CubeStagedMatmulMicrokernel`].
    pub use_shuffle: bool,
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
    };
}

impl Default for CubeCompositionSettings {
    fn default() -> Self {
        Self::DEFAULT
    }
}
