use crate::kernels::dense::routines::cube::widths_in_blocks;
use crate::kernels::{MatmulBlueprint, MatmulPartitioning, MatmulRoutineProblem};
use cubecl::tile::StageStorage;
use cubecl::tile::launch::{VectorRequirement, Vectorization};
use cubecl::tile::layout::ElemAlignment;
use cubek_microkernel::matmul::cube::CubeStagedResolved;
use cubek_microkernel::matmul::hypercube::HypercubeStagedMicrokernel;
use cubek_microkernel::matmul::{MatmulOperand, MatmulOperands, MatmulWorkItem};
use cubek_std::Hardware;
use cubek_std::layout::stored::BlockScales;
use cubek_std::microkernel::Microkernel;

/// Builds the hypercube blueprint for `item` using the resolved cube microkernel and stage storage.
/// Float products use the widest accesses each buffer and the microkernel allow. Block-split
/// products use [`widths_in_blocks`]. In both cases, the output width must fit a vector of sum
/// elements and respect the alignment of the partials workspace at `partials_start_bytes`.
pub(super) fn hypercube_blueprint(
    hw: &Hardware,
    problem: &MatmulRoutineProblem,
    item: &MatmulWorkItem,
    resolved: CubeStagedResolved,
    partitioning: MatmulPartitioning,
    block_scales: MatmulOperands<BlockScales>,
    partials_start_bytes: u64,
) -> MatmulBlueprint<HypercubeStagedMicrokernel, StageStorage> {
    let microkernel = HypercubeStagedMicrokernel {
        cube: resolved.microkernel,
    };
    let storage = resolved.storage;
    let sum = problem.sum();
    let partials_start = ElemAlignment::at_start(partials_start_bytes, sum.size());
    let sum_ceiling = hw.vector_ceiling(sum);
    match item.blocks {
        None => {
            assert_eq!(
                partitioning.as_tile().fillers() as usize,
                microkernel.cube.fill.filling_planes,
                "a cube is launched over its launch tiling, beside the planes its fill sets aside"
            );
            let mut vectorization = Vectorization::new();
            microkernel.vectorize(&partitioning.cube_space(), &mut vectorization);
            vectorization.require(VectorRequirement::Access {
                operand: MatmulOperand::Out,
                elements: sum_ceiling,
            });
            vectorization.require(VectorRequirement::Aligned {
                operand: MatmulOperand::Out,
                alignment: partials_start,
            });
            MatmulBlueprint::new(
                hw,
                problem,
                microkernel,
                partitioning,
                vectorization,
                storage,
            )
        }
        Some(_) => MatmulBlueprint {
            widths: widths_in_blocks(
                hw,
                problem,
                item,
                &microkernel.cube,
                &partitioning,
                &storage,
                |vectorization| {
                    vectorization.require(VectorRequirement::Access {
                        operand: MatmulOperand::Out,
                        elements: sum_ceiling,
                    });
                    vectorization.require(VectorRequirement::Aligned {
                        operand: MatmulOperand::Out,
                        alignment: partials_start,
                    });
                },
            ),
            block_scales,
            microkernel,
            partitioning,
            shared_memory: storage,
        },
    }
}
