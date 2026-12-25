use crate::kernels::{MatmulPartitioning, MatmulRoutineProblem};
use cubecl::ir::{ElemType, UIntKind};
use cubecl::tile::launch::{VectorRequirement, Vectorization};
use cubek_microkernel::matmul::cube::CubeStagedIntegerMatmulMicrokernel;
use cubek_microkernel::matmul::{MatmulMicrokernel, MatmulOperand, MatmulOperands};
use cubek_std::Hardware;
use cubek_std::microkernel::Microkernel;

/// The element of the words both inputs are read in.
const WORD: ElemType = ElemType::UInt(UIntKind::U32);

/// The values one line of each operand of `problem` holds, words for an input, as `microkernel`
/// reads them placed by `partitioning`: the widest its accesses, its buffer and the device admit.
pub fn line_widths(
    hw: &Hardware,
    problem: &MatmulRoutineProblem,
    microkernel: &CubeStagedIntegerMatmulMicrokernel,
    partitioning: &MatmulPartitioning,
) -> MatmulOperands<usize> {
    let mut vectorization = Vectorization::new();
    microkernel.vectorize(&partitioning.cube_space(), &mut vectorization);
    let orders = microkernel.statement().orders;
    problem.require_read(MatmulOperand::Out, orders, &mut vectorization);
    for operand in MatmulOperand::INPUTS {
        let start_words = problem.start_bytes.get(operand) as usize / WORD.size();
        if start_words > 0 {
            vectorization.require(VectorRequirement::Access {
                operand,
                elements: start_words,
            });
        }
    }
    MatmulOperands::all(()).map(|operand, ()| {
        vectorization.width(operand, |operand| match operand {
            MatmulOperand::Out => hw.vector_ceiling(problem.elements.out),
            MatmulOperand::Lhs | MatmulOperand::Rhs => hw.vector_ceiling(WORD),
        })
    })
}
