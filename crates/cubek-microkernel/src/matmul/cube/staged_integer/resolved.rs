use super::block::IntegerUnitBlock;
use super::microkernel::cube_staged_integer_microkernel;
use cubecl::tile::launch::ServedDestination;
use cubecl::tile::stage::{Pipelining, RingRoom};
use cubecl::tile::{Dimension, Region, StageStorage, Tile, Walk};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};
use cubek_std::microkernel::RingLayout;

/// What a cube runs of a
/// [`CubeStagedIntegerMatmulMicrokernel`](super::CubeStagedIntegerMatmulMicrokernel) placed in its
/// box: the partitioning it is walked by states the rest.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedIntegerMatmulResolved {
    #[cube(comptime)]
    walk: CubeStagedIntegerWalk,
}

/// How a cube walks its box, as its microkernel's plan and the device settle it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedIntegerWalk {
    /// What a unit contracts at once.
    pub block: IntegerUnitBlock,
    /// The dimensions the rows and the columns of the output lie along.
    pub output: [Dimension; 2],
    pub pipelining: Pipelining,
    /// The room its ring is laid out in.
    pub room: RingRoom,
}

/// A [`CubeStagedIntegerMatmulMicrokernel`](super::CubeStagedIntegerMatmulMicrokernel) as a device
/// runs it in its box.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CubeStagedIntegerMatmulResolution {
    pub walk: CubeStagedIntegerMatmulResolved,
    /// How a stage lays its codes out.
    pub storage: StageStorage,
    /// The ring the tile lays out in the walk's room, at its largest.
    pub ring: RingLayout,
}

#[cube]
impl CubeStagedIntegerMatmulResolved {
    /// One cube's box of the output, `a · b` over `run`, its run of `K`, handed to `dest` at
    /// `cube` (`cube_staged_integer_microkernel`). The scale a whole operand shares is applied
    /// once, as the sum drains.
    ///
    /// # Assumptions
    ///
    /// - Every unit of the cube calls it with the same `run`, `cube` and `storage`.
    /// - `a` and `b` are bound as whole words of 8-bit codes along `K`, under their block scales.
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
        cube_staged_integer_microkernel::<EA, D>(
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

impl CubeStagedIntegerMatmulResolved {
    /// The microkernel walking its box as `walk` says.
    pub fn new(walk: CubeStagedIntegerWalk) -> Self {
        Self { walk }
    }
}
