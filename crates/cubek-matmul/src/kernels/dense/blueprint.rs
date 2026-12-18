use crate::kernels::{CubeStagedMatmulRoutineWalk, MatmulPartitioning, MatmulRoutineProblem};
use cubecl::tile::Dimension;
use cubecl::tile::launch::{VectorRequirement, Vectorization};
use cubecl::tile::layout::ElemAlignment;
use cubek_compose::{CompositionBlueprint, ContractMicrokernel, MicrokernelNode};
use cubek_microkernel::matmul::cube::{
    CubeShuffleMatmulMicrokernel, CubeShuffleMatmulResolved, CubeStagedMatmulMicrokernel,
};
use cubek_microkernel::matmul::{
    MatmulBlocks, MatmulDimensions, MatmulMicrokernel, MatmulOperand, MatmulOperands,
    MatmulWorkItem,
};
use cubek_std::Hardware;
use cubek_std::layout::BindingOrder;
use cubek_std::layout::stored::{BlockScales, Packing};
use cubek_std::matmul_dimensions::{K, N, NI};
use cubek_std::scope::Scope;

const SINGLE_UNROLL_COUNT: u8 = 1;

/// What a routine's launch compiles: the microkernel, the partitioning that places its
/// work items, the width each operand binds at, and what its cubes walk beside the microkernel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MatmulBlueprint<M, SM = ()> {
    pub microkernel: M,
    pub partitioning: MatmulPartitioning,
    pub widths: MatmulOperands<usize>,
    /// How each packed operand's block scales are bound when stages are filled without TMA.
    pub block_scales: MatmulOperands<BlockScales>,
    /// What a cube staged or hypercube routine's cubes walk, as its microkernel's resolution
    /// settled it: the resolved walk each cube runs, its ring's room counted, and how a stage it
    /// holds lays its cells out
    /// ([`CubeStagedMatmulRoutineWalk`](crate::kernels::CubeStagedMatmulRoutineWalk),
    /// [`HypercubeLastArrivalMatmulRoutineWalk`](crate::kernels::HypercubeLastArrivalMatmulRoutineWalk));
    /// `()` for a routine whose cubes walk no stages.
    pub shared_memory: SM,
}

impl<M: MatmulMicrokernel, SM> MatmulBlueprint<M, SM> {
    /// `microkernel` placed by `partitioning`, shared memory laid out as `shared_memory`: the
    /// blueprint once its widths are settled.
    pub fn new(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
        microkernel: M,
        partitioning: MatmulPartitioning,
        mut vectorization: Vectorization<MatmulOperand>,
        shared_memory: SM,
    ) -> Self {
        let orders = microkernel.statement().orders;
        problem.require_reads(orders, &mut vectorization);
        for operand in MatmulOperand::ALL {
            let innermost = MatmulDimensions::MNK.of(orders.innermost(operand));
            if partitioning.overhangs(innermost) {
                vectorization.require(VectorRequirement::masked(
                    operand,
                    partitioning.space(),
                    innermost,
                ));
            }
        }
        let widths = orders.map(|operand, _| {
            vectorization.width(operand, |operand| {
                hw.vector_ceiling(problem.elements.get(operand))
            })
        });
        Self {
            microkernel,
            partitioning,
            widths,
            block_scales: MatmulOperands::all(BlockScales::Fields),
            shared_memory,
        }
    }
}

impl<M> MatmulBlueprint<M> {
    /// `microkernel` placed by `partitioning` for a product against an rhs packed as `rhs` says,
    /// intersecting float operand widths against `hw.vector_ceiling`, buffer alignments, start
    /// offsets, and masked output overhangs along `NI`.
    pub fn packed(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
        rhs: &Packing,
        microkernel: M,
        partitioning: MatmulPartitioning,
    ) -> Self {
        let operand = &rhs.operand;
        let lined = operand.lined();
        let along = |dimension| match lined == dimension {
            true => operand.read(dimension),
            false => 1,
        };
        let lhs_width = match problem.inputs.lhs.packing() {
            Some(lhs_packing) if lhs_packing.operand.tile_order().is_none() => {
                let block_limit = lhs_packing.operand.scale(K).unwrap_or(along(K));
                along(K).min(block_limit)
            }
            Some(_) => along(K),
            None => {
                let mut vec = Vectorization::new();
                vec.require(VectorRequirement::Aligned {
                    operand: MatmulOperand::Lhs,
                    alignment: problem.alignment(MatmulOperand::Lhs, BindingOrder::Stated),
                });
                vec.require(VectorRequirement::Aligned {
                    operand: MatmulOperand::Lhs,
                    alignment: ElemAlignment::at_start(
                        problem.start_bytes.lhs,
                        problem.elements.lhs.size(),
                    ),
                });
                // Cap float `lhs` to the hardware's vector ceiling (e.g. 8 for `bf16`/`f16` on
                // 128-bit load devices) and the rhs scale block size so untiled `lhs` never
                // exceeds `KI` when `rhs` spans multiple scale blocks (e.g. 32-element NVFP4
                // loads).
                let block_limit = operand.scale(K).unwrap_or(along(K));
                let ceiling = along(K)
                    .min(block_limit)
                    .min(hw.vector_ceiling(problem.elements.lhs));
                vec.width(MatmulOperand::Lhs, |_| ceiling)
            }
        };
        let out_width = {
            let mut vec = Vectorization::new();
            vec.require(VectorRequirement::Aligned {
                operand: MatmulOperand::Out,
                alignment: problem.alignment(MatmulOperand::Out, BindingOrder::Stated),
            });
            vec.require(VectorRequirement::Aligned {
                operand: MatmulOperand::Out,
                alignment: ElemAlignment::at_start(
                    problem.start_bytes.out,
                    problem.elements.out.size(),
                ),
            });
            if partitioning.overhangs(NI) {
                vec.require(VectorRequirement::masked(
                    MatmulOperand::Out,
                    partitioning.space(),
                    NI,
                ));
            }
            let ceiling = along(N).min(hw.vector_ceiling(problem.elements.out));
            vec.width(MatmulOperand::Out, |_| ceiling)
        };
        Self {
            microkernel,
            partitioning,
            widths: MatmulOperands {
                lhs: lhs_width,
                rhs: operand.read_values(),
                out: out_width,
            },
            block_scales: MatmulOperands::all(BlockScales::Fields),
            shared_memory: (),
        }
    }
}

impl MatmulBlueprint<CubeStagedMatmulMicrokernel, CubeStagedMatmulRoutineWalk> {
    /// Builds the compile-time [`CompositionBlueprint`] for a prepared cube-staged matmul,
    /// preserving dynamic extents and block-scaled compiled dimensions.
    pub(crate) fn to_composition_blueprint(&self, item: &MatmulWorkItem) -> CompositionBlueprint {
        let compiled = compiled_block_dimensions(item);
        CompositionBlueprint::single_with(
            Scope::Cube,
            self.partitioning.kernel_compiling(&compiled),
            MicrokernelNode::Contract(ContractMicrokernel::CubeStaged(self.shared_memory.walk)),
            self.shared_memory.storage.clone(),
            self.microkernel.pipelining().stage_count() as u16,
            SINGLE_UNROLL_COUNT,
        )
    }
}

impl MatmulBlueprint<CubeShuffleMatmulMicrokernel> {
    /// Builds the compile-time [`CompositionBlueprint`] for a prepared cube-shuffle matmul using
    /// `resolved` (which may specialize for one or multiple column roles).
    pub(crate) fn to_composition_blueprint(
        &self,
        item: &MatmulWorkItem,
        resolved: CubeShuffleMatmulResolved,
    ) -> CompositionBlueprint {
        let compiled = compiled_block_dimensions(item);
        CompositionBlueprint::single(
            Scope::Cube,
            self.partitioning.kernel_compiling(&compiled),
            MicrokernelNode::Contract(ContractMicrokernel::CubeShuffle {
                microkernel: resolved,
                reads: self.microkernel.reads(item),
                persistent: self.partitioning.shares_boxes(),
            }),
        )
    }
}

fn compiled_block_dimensions(item: &MatmulWorkItem) -> Vec<Dimension> {
    item.blocks
        .as_ref()
        .map(MatmulBlocks::scaled_dimensions)
        .unwrap_or_default()
}
