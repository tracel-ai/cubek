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
            let start_words = self.problem.start_bytes.get(operand) as usize / PACKED_WORD.size();
            if start_words > 0 {
                vectorization.require(VectorRequirement::Access {
                    operand,
                    elements: start_words,
                });
            }
        }
        MatmulOperands::all(()).map(|operand, ()| {
            vectorization.width(operand, |operand| match operand {
                MatmulOperand::Out => hw.vector_ceiling(self.problem.elements.out),
                MatmulOperand::Lhs | MatmulOperand::Rhs => hw.vector_ceiling(PACKED_WORD),
            })
        })
    }
}
