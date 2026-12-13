use crate::kernels::dense::routines::cube::widths_in_blocks;
use crate::kernels::{MatmulBlueprint, MatmulPartitioning, MatmulRoutineProblem};
use cubecl::tile::StageStorage;
use cubecl::tile::launch::{VectorRequirement, Vectorization};
use cubecl::tile::layout::ElemAlignment;
use cubek_microkernel::matmul::hypercube::HypercubeStagedMatmulMicrokernel;
use cubek_microkernel::matmul::{MatmulOperand, MatmulOperands, MatmulWorkItem};
use cubek_std::Hardware;
use cubek_std::layout::stored::BlockScales;
use cubek_std::microkernel::Microkernel;

/// The blueprint of a hypercube routine whose cubes run `microkernel` on `item`, placed as
/// `partitioning` places them and staging as `storage` lays the stages out. Over a float product,
/// each operand as wide as its buffer and the microkernel let it, the output no wider than a line
/// of the sum the cubes meet in and aligned with the partials workspace start (`partials_start_bytes`).
/// Over a block-split space, the widths a cube staged routine binds there ([`widths_in_blocks`]),
/// constrained by the same sum-element and partials-start requirements.
#[allow(clippy::too_many_arguments)]
pub(super) fn hypercube_blueprint(
    hw: &Hardware,
    problem: &MatmulRoutineProblem,
    item: &MatmulWorkItem,
    microkernel: HypercubeStagedMatmulMicrokernel,
    partitioning: MatmulPartitioning,
    block_scales: MatmulOperands<BlockScales>,
    storage: StageStorage,
    partials_start_bytes: u64,
) -> MatmulBlueprint<HypercubeStagedMatmulMicrokernel, StageStorage> {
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
