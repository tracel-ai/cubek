use super::microkernel::cube_staged_registers_microkernel;
use crate::matmul::unit::UnitRegistersMatmulMicrokernel;
use cubecl::ir::ElemType;
use cubecl::tile::launch::ServedDestination;
use cubecl::tile::stage::{Pipelining, RingRoom};
use cubecl::tile::{Region, StageStorage, Tile, Walk};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};
use cubek_std::microkernel::RingLayout;

/// What a cube runs of a
/// [`CubeStagedRegistersMatmulMicrokernel`](super::CubeStagedRegistersMatmulMicrokernel) placed in
/// its box: the partitioning it is walked by states the rest.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedRegistersMatmulResolved {
    #[cube(comptime)]
    walk: CubeStagedRegistersWalk,
}

/// How a cube walks its box, as its microkernel's plan and the device settle it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedRegistersWalk {
    /// What a unit runs on one cell of its block.
    pub cell: UnitRegistersMatmulMicrokernel,
    /// The element the fill decodes what lies in words into.
    pub decoded: Option<ElemType>,
    pub pipelining: Pipelining,
    /// The room its ring is laid out in.
    pub room: RingRoom,
}

/// A [`CubeStagedRegistersMatmulMicrokernel`](super::CubeStagedRegistersMatmulMicrokernel) as a
/// device runs it in its box.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CubeStagedRegistersMatmulResolution {
    pub walk: CubeStagedRegistersMatmulResolved,
    /// How a stage lays its cells out.
    pub storage: StageStorage,
    /// The ring the tile lays out in the walk's room, at its largest.
    pub ring: RingLayout,
}

#[cube]
impl CubeStagedRegistersMatmulResolved {
    /// One cube's box of the output, `a · b` over `run`, its run of `K`, handed to `dest` at
    /// `cube` (`cube_staged_registers_microkernel`). The scale a whole operand shares is applied
    /// once, as the sum drains.
    ///
    /// # Assumptions
    ///
    /// - Every unit of the cube calls it with the same `run`, `cube` and `storage`.
    /// - `storage` is the one it was resolved with, and `cube` a box of the partitioning its
    ///   microkernel's statement tiles.
    /// - A cube barrier comes between this call's last read of shared memory and the next write
    ///   into it, such as the next box's first stage fill.
    ///
    /// # Guarantees
    ///
    /// - `dest` receives the cube's box at `cube` once, every unit of the cube taking part.
    pub fn matmul<EA: Numeric, D: ServedDestination>(
        &self,
        run: Walk,
        a: &Tile,
        b: &Tile,
        dest: &D,
        cube: &Region,
        #[comptime] storage: StageStorage,
    ) {
        cube_staged_registers_microkernel::<EA, D>(
            run,
            a,
            b,
            dest,
            cube,
            comptime!(self.walk),
            storage,
        )
    }
}

impl CubeStagedRegistersMatmulResolved {
    /// The microkernel walking its box as `walk` says.
    pub fn new(walk: CubeStagedRegistersWalk) -> Self {
        Self { walk }
    }
}
