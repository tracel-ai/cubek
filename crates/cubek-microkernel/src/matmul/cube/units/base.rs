use super::microkernel::cube_units_microkernel;
use crate::matmul::unit::UnitRegistersMatmulMicrokernel;
use cubecl::tile::launch::ServedDestination;
use cubecl::tile::{Dimension, Region, StageStorage, Tile, Walk};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};

/// A cube contracting its box of the output out of stages of both operands, each unit its own
/// block in its registers. It asks no matrix instruction of the hardware, and reads each value of
/// global memory once a cube where units reading for themselves read it once a block.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeUnitsMatmulMicrokernel {
    /// The block each unit holds.
    #[cube(comptime)]
    block: UnitRegistersMatmulMicrokernel,
    /// The dimension along which units start at different steps of a stage.
    #[cube(comptime)]
    staggered: Option<Dimension>,
}

impl CubeUnitsMatmulMicrokernel {
    /// The microkernel whose units each hold `block`, those apart along `staggered` starting at
    /// different steps of a stage: for the rows of an operand laid along the contraction, which
    /// units at one step read on one bank of shared memory.
    pub const fn new(block: UnitRegistersMatmulMicrokernel, staggered: Option<Dimension>) -> Self {
        Self { block, staggered }
    }

    /// The block each unit holds.
    pub const fn block(&self) -> &UnitRegistersMatmulMicrokernel {
        &self.block
    }
}

#[cube]
impl CubeUnitsMatmulMicrokernel {
    /// `c = a · b` over `run`, the cube's box at `cube` handed to `dest`
    /// (`cube_units_microkernel`).
    ///
    /// # Assumptions
    ///
    /// - Every unit of the cube calls it with the same `run`, `cube` and `storage`.
    /// - The partitioning of `cube` hands each unit one block of this microkernel's.
    ///
    /// # Guarantees
    ///
    /// - `dest` receives the cube's box at `cube` once, every unit writing its own block.
    pub fn matmul<EA: Numeric, D: ServedDestination>(
        &self,
        run: Walk,
        a: &Tile,
        b: &Tile,
        dest: &D,
        cube: &Region,
        #[comptime] storage: StageStorage,
    ) {
        cube_units_microkernel::<EA, D>(run, a, b, dest, cube, self.block, self.staggered, storage)
    }
}
