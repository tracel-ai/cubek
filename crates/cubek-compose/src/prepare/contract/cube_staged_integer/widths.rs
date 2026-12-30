use cubecl::tile::launch::{VectorRequirement, Vectorization};
use cubek_microkernel::matmul::cube::CubeStagedIntegerMatmulMicrokernel;
use cubek_microkernel::matmul::{MatmulMicrokernel, MatmulOperand, MatmulOperands};
use cubek_std::Hardware;
use cubek_std::microkernel::Microkernel;

use crate::prepare::contract::cube_staged::CubeStagedContractPreparer;
use crate::prepare::contract::specs::{PACKED_WORD, TiledContractProblem};
use crate::prepare::contract::tiled_partitioning::TiledPartitioning;

/// Settles how many words one line of each input holds, and how many values one of the output, as a
/// microkernel placed by a partitioning reads them.
pub struct WordWidthResolver<'a> {
    problem: &'a TiledContractProblem,
    microkernel: &'a CubeStagedIntegerMatmulMicrokernel,
    partitioning: &'a TiledPartitioning,
}

impl<'a> WordWidthResolver<'a> {
    pub const fn new(
        problem: &'a TiledContractProblem,
        microkernel: &'a CubeStagedIntegerMatmulMicrokernel,
        partitioning: &'a TiledPartitioning,
    ) -> Self {
        Self {
            problem,
            microkernel,
            partitioning,
        }
    }

    /// The widest lines the accesses, the buffers and `hw` admit.
    pub fn resolve(&self, hw: &Hardware) -> MatmulOperands<usize> {
        let mut vectorization = Vectorization::new();
        self.microkernel
            .vectorize(&self.partitioning.cube_space(), &mut vectorization);
        CubeStagedContractPreparer::require_read(
            self.problem,
            MatmulOperand::Out,
            self.microkernel.statement().orders,
            &mut vectorization,
        );
        for operand in MatmulOperand::INPUTS {
            let start_words = self.problem.start_words(operand);
            if start_words > 0 {
                vectorization.require(VectorRequirement::Access {
                    operand,
                    elements: start_words,
                });
            }
        }
        let ceiling_elems = MatmulOperands {
            lhs: PACKED_WORD,
            rhs: PACKED_WORD,
            out: self.problem.elements.out,
        };
        ceiling_elems.map(|operand, elem| vectorization.width(operand, |_| hw.vector_ceiling(elem)))
    }
}
