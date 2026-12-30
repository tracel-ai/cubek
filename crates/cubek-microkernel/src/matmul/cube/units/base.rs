use super::microkernel::cube_units_microkernel;
use crate::matmul::unit::UnitRegistersMatmulMicrokernel;
use crate::matmul::{MatmulLayout, MatmulOperand, MatmulWorkItem};
use cubecl::tile::launch::{ServedDestination, VectorRequirement, Vectorization};
use cubecl::tile::stage::Pipelining;
use cubecl::tile::{Dimension, Region, StageStorage, Tile, Walk};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};
use cubek_std::microkernel::Microkernel;

/// A cube contracting its box of the output out of stages of both operands, each unit its own
/// block in its registers. It asks no matrix instruction of the hardware, and reads each value of
/// global memory once a cube where units reading for themselves read it once a block.
///
/// An lhs stored along the rows is contracted transposed, `cᵗ = bᵗ · aᵗ`: its lines then lie along
/// the output's.
///
/// It walks any contracted dimensions, as a convolution's taps, over float inputs read as stored.
/// For a matrix product along `K` alone, or packed inputs, use
/// [`CubeStagedRegistersMatmulMicrokernel`](crate::matmul::cube::CubeStagedRegistersMatmulMicrokernel).
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeUnitsMatmulMicrokernel {
    /// The block each unit holds.
    #[cube(comptime)]
    unit: UnitRegistersMatmulMicrokernel,
    /// Whether it contracts the transposed product.
    #[cube(comptime)]
    is_transposed: bool,
}

impl CubeUnitsMatmulMicrokernel {
    /// The stages it holds in flight.
    pub const PIPELINING: Pipelining = Pipelining::SINGLE;

    /// The microkernel whose units each hold `unit`'s block of `item`.
    pub fn new(unit: UnitRegistersMatmulMicrokernel, item: &MatmulWorkItem) -> Self {
        Self {
            unit,
            is_transposed: item.layouts.lhs == MatmulLayout::Col,
        }
    }

    /// Whether it contracts the transposed product.
    pub fn is_transposed(&self) -> bool {
        self.is_transposed
    }

    /// The dimension the output it writes is lined along, which its tile lists last.
    pub fn output_lined_along(&self) -> Dimension {
        let dimensions = self.unit.dimensions();
        match self.is_transposed {
            true => dimensions.m,
            false => dimensions.n,
        }
    }

    /// What its units ask of the lines they read and write. Transposed, the lhs is lined with the
    /// output along the rows, and the rhs read in lines of the block's columns.
    pub fn vectorize(&self, vectorization: &mut Vectorization<MatmulOperand>) {
        if !self.is_transposed {
            return self.unit.vectorize(&(), vectorization);
        }
        let block = self.unit.block();
        let requirements = [
            VectorRequirement::Access {
                operand: MatmulOperand::Out,
                elements: block.rows.get(),
            },
            VectorRequirement::Together {
                operand: MatmulOperand::Lhs,
                with: MatmulOperand::Out,
            },
            VectorRequirement::Access {
                operand: MatmulOperand::Rhs,
                elements: block.columns.get(),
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
        if comptime!(self.is_transposed) {
            // No line runs along the contraction, so units reading one step meet on no bank.
            cube_units_microkernel::<EA, D>(
                run,
                b,
                a,
                dest,
                cube,
                comptime!(self.unit),
                comptime!(None),
                storage,
            )
        } else {
            cube_units_microkernel::<EA, D>(
                run,
                a,
                b,
                dest,
                cube,
                comptime!(self.unit),
                comptime!(Some(self.unit.dimensions().m)),
                storage,
            )
        }
    }
}
