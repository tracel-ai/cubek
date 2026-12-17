//! Cube-scope composition settings ([`CubeCompositionSettings`]).

use cubecl::tile::stage::Pipelining;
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
}
