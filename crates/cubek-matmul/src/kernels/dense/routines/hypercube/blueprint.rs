use super::last_arrival::HypercubeLastArrivalMatmulRoutineWalk;
use crate::kernels::dense::routines::cube::{widths_in_blocks, widths_in_blocks_staged_out};
use crate::kernels::{MatmulBlueprint, MatmulPartitioning, MatmulRoutineProblem};
use cubecl::tile::launch::{VectorRequirement, Vectorization};
use cubecl::tile::layout::ElemAlignment;
use cubek_microkernel::matmul::hypercube::HypercubeStagedMatmulMicrokernel;
use cubek_microkernel::matmul::{MatmulOperand, MatmulOperands, MatmulWorkItem};
use cubek_std::Hardware;
use cubek_std::layout::stored::BlockScales;
use cubek_std::microkernel::Microkernel;

/// The blueprint of a hypercube routine whose cubes run `microkernel` on `item`, placed as
/// `partitioning` places them and walking as `walk` says. Over a float product,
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
    walk: HypercubeLastArrivalMatmulRoutineWalk,
    partials_start_bytes: u64,
) -> MatmulBlueprint<HypercubeStagedMatmulMicrokernel, HypercubeLastArrivalMatmulRoutineWalk> {
    let sum = problem.sum();
    let partials_start = ElemAlignment::at_start(partials_start_bytes, sum.size());
    let sum_ceiling = hw.vector_ceiling(sum);
    let mut microkernel = microkernel;
    let mut walk = walk;
    match item.blocks {
        None => {
            assert_eq!(
                partitioning.as_tile().fillers() as usize,
                microkernel.cube().fill().filling_planes,
                "a cube is launched over its launch tiling, beside the planes its fill sets aside"
            );
            let build = |mk: HypercubeStagedMatmulMicrokernel,
                         w: HypercubeLastArrivalMatmulRoutineWalk| {
                let mut vectorization = Vectorization::new();
                mk.vectorize(&partitioning.cube_space(), &mut vectorization);
                vectorization.require(VectorRequirement::Access {
                    operand: MatmulOperand::Out,
                    elements: sum_ceiling,
                });
                vectorization.require(VectorRequirement::Aligned {
                    operand: MatmulOperand::Out,
                    alignment: partials_start,
                });
                MatmulBlueprint::new(hw, problem, mk, partitioning.clone(), vectorization, w)
            };
            let blueprint = build(microkernel, walk.clone());
            if let Some(widened) = microkernel.staged_drain_width()
                && blueprint.widths.out != widened
            {
                microkernel = microkernel.without_staged_drain();
                walk.walk = walk.walk.without_staged_drain();
                build(microkernel, walk)
            } else {
                blueprint
            }
        }
        Some(_) => {
            let cube = *microkernel.cube();
            let storage = walk.storage.clone();
            let build_widths = |include_plane_line: bool| {
                let extra = |vectorization: &mut Vectorization<MatmulOperand>| {
                    vectorization.require(VectorRequirement::Access {
                        operand: MatmulOperand::Out,
                        elements: sum_ceiling,
                    });
                    vectorization.require(VectorRequirement::Aligned {
                        operand: MatmulOperand::Out,
                        alignment: partials_start,
                    });
                };
                if include_plane_line {
                    widths_in_blocks(hw, problem, item, &cube, &partitioning, &storage, extra)
                } else {
                    widths_in_blocks_staged_out(
                        hw,
                        problem,
                        item,
                        &cube,
                        &partitioning,
                        &storage,
                        extra,
                    )
                }
            };
            let mut widths = build_widths(microkernel.staged_drain_width().is_none());
            if let Some(widened) = microkernel.staged_drain_width()
                && widths.out != widened
            {
                microkernel = microkernel.without_staged_drain();
                walk.walk = walk.walk.without_staged_drain();
                widths = build_widths(true);
            }
            MatmulBlueprint {
                widths,
                block_scales,
                microkernel,
                partitioning,
                shared_memory: walk,
            }
        }
    }
}
