use super::microkernel::cube_units_microkernel;
use crate::matmul::MatmulOperand;
use crate::matmul::unit::UnitRegistersMatmulMicrokernel;
use cubecl::tile::launch::{ServedDestination, VectorRequirement, Vectorization};
use cubecl::tile::{Dimension, Region, StageStorage, Tile, Walk};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};
use cubek_std::microkernel::Microkernel;

/// A cube contracting its box of the output out of stages of both operands, each unit its own
/// block in its registers. It asks no matrix instruction of the hardware, and reads each value of
/// global memory once a cube where units reading for themselves read it once a block.
///
/// It walks any contracted dimensions, as a convolution's taps, over float inputs read as stored.
/// For a matrix product along `K` alone, or packed inputs, use
/// [`CubeStagedRegistersMatmulMicrokernel`](crate::matmul::cube::CubeStagedRegistersMatmulMicrokernel).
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

    /// What the units ask of the lines of a product they compute, or of the one they compute
    /// transposed: the lhs then lined with the output along the rows, and the rhs in lines of the
    /// block's columns, each value of one a column.
    pub fn vectorize(&self, is_transposed: bool, vectorization: &mut Vectorization<MatmulOperand>) {
        if !is_transposed {
            return self.block.vectorize(&(), vectorization);
        }
        let requirements = [
            VectorRequirement::Access {
                operand: MatmulOperand::Out,
                elements: self.block.block().rows.get(),
            },
            VectorRequirement::Together {
                operand: MatmulOperand::Lhs,
                with: MatmulOperand::Out,
            },
            VectorRequirement::Access {
                operand: MatmulOperand::Rhs,
                elements: self.block.block().columns.get(),
            },
        ];
        for requirement in requirements {
            vectorization.require(requirement);
        }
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
