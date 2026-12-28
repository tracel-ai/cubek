//! One launch of a routine: the microkernel it runs and how it binds.

use crate::kernels::{AttentionBackwardProblem, WalkCount};
use cubecl::tile::Partitioning;
use cubecl::tile::launch::{VectorRequirement, Vectorization};
use cubecl::tile::layout::ElemAlignment;
use cubek_microkernel::dual_contract::{B, DV, G, KV, Q, S};
use cubek_microkernel::dual_contract_grad::{
    DualContractGradOperand, DualContractGradOperands, DualContractGradWorkItem,
};
use cubek_microkernel::row_reduce::plane::dot::{
    PlaneRowDotMicrokernel, RowDotOperand, RowDotWorkItem,
};
use cubek_std::Hardware;
use cubek_std::microkernel::{ArithmeticInstruction, KernelEstimate, Microkernel, UnitWork};
use cubek_std::routine::Grid;

/// A microkernel of this kind, as a walk reads it.
pub trait AttentionBackwardMicrokernel:
    Microkernel<
        WorkItem = DualContractGradWorkItem,
        Operand = DualContractGradOperand,
        CubeSpace = (),
    > + core::fmt::Display
{
}

impl<M> AttentionBackwardMicrokernel for M where
    M: Microkernel<
            WorkItem = DualContractGradWorkItem,
            Operand = DualContractGradOperand,
            CubeSpace = (),
        > + core::fmt::Display
{
}

/// One launch of a routine: its microkernel, the partitioning that places its work items, the
/// width each operand binds at, the grid it spawns, and how the routine lays out the shared
/// memory the walk holds; `()` for one that holds none.
#[derive(Debug, Clone)]
pub struct AttentionBackwardWalk<M, SM = ()> {
    pub microkernel: M,
    pub partitioning: Partitioning,
    pub widths: DualContractGradOperands<usize>,
    pub grid: Grid,
    pub shared_memory: SM,
}

impl<M: AttentionBackwardMicrokernel, SM> AttentionBackwardWalk<M, SM> {
    /// `microkernel` placed by `partitioning` on `grid`, shared memory laid out as
    /// `shared_memory`, its widths settled.
    ///
    /// To the requirements the microkernel enqueues, the binding adds its own: each operand's
    /// buffer alignment, where its view starts, and the masking of an operand whose innermost
    /// dimension the tiles overhang. Each operand then binds at the widest width this device reads
    /// its element in that they admit.
    pub(crate) fn new(
        hw: &Hardware,
        problem: &AttentionBackwardProblem,
        microkernel: M,
        partitioning: Partitioning,
        grid: Grid,
        shared_memory: SM,
    ) -> Self {
        let mut vectorization = Vectorization::new();
        microkernel.vectorize(&(), &mut vectorization);
        let elements = problem.elements();
        for operand in DualContractGradOperand::ALL {
            vectorization.require(VectorRequirement::Aligned {
                operand,
                alignment: problem.elem_alignments.get(operand),
            });
            vectorization.require(VectorRequirement::Aligned {
                operand,
                alignment: ElemAlignment::at_start(
                    problem.start_bytes.get(operand),
                    elements.get(operand).size(),
                ),
            });
            if partitioning.overhangs(operand.innermost()) {
                vectorization.require(VectorRequirement::masked(
                    operand,
                    partitioning.space(),
                    operand.innermost(),
                ));
            }
        }
        let widths = elements
            .map(|operand, &element| vectorization.width(operand, |_| hw.vector_ceiling(element)));
        Self {
            microkernel,
            partitioning,
            widths,
            grid,
            shared_memory,
        }
    }

    /// The estimate of this launch for `problem`: its grid, the work its microkernel holds in its
    /// units, and the staging `count` states.
    pub(crate) fn estimate(
        &self,
        problem: &AttentionBackwardProblem,
        count: &WalkCount,
    ) -> KernelEstimate {
        let mut estimate = KernelEstimate::from(&self.grid);
        self.microkernel
            .estimate(&problem.work_item(), &(), self.grid.planes(), &mut estimate);
        count.count(problem, &mut estimate);
        estimate
    }
}

impl<M, SM> AttentionBackwardWalk<M, SM> {
    /// The partitioning the walk's kernel compiles against: every extent a launch varies — the
    /// batches, the key heads, the queries and the keys — left to the launch, and the group and
    /// the dims a row spans compiled in, which a row's registers are sized by.
    pub(crate) fn kernel_partitioning(&self) -> Partitioning {
        Partitioning::new(
            self.partitioning
                .space()
                .clone()
                .with_dynamic(&[B, KV, Q, S]),
            self.partitioning.levels().to_vec(),
        )
    }

    /// Caps the vector widths of `operands` to `hw`'s vector ceiling for
    /// [`AttentionBackwardProblem::SUM`], used when those operands bind an `f32` accumulation
    /// buffer beside a narrower problem element.
    pub(crate) fn cap_sum_widths(
        mut self,
        hw: &Hardware,
        operands: &[DualContractGradOperand],
    ) -> Self {
        let sum_ceiling = hw.vector_ceiling(AttentionBackwardProblem::SUM);
        self.widths = self
            .widths
            .map(|operand, &width| match operands.contains(&operand) {
                true => width.min(sum_ceiling),
                false => width,
            });
        self
    }

    /// Where this walk places its work, without its microkernel or its shared memory: what a
    /// kernel running after it under the same planes binds on, such as a cast out of the sums the
    /// walk added into.
    pub(crate) fn placement(&self) -> AttentionBackwardWalk<()> {
        AttentionBackwardWalk {
            microkernel: (),
            partitioning: self.partitioning.clone(),
            widths: self.widths,
            grid: self.grid.clone(),
            shared_memory: (),
        }
    }
}

impl AttentionBackwardWalk<PlaneRowDotMicrokernel> {
    /// Settles widths for [`PlaneRowDotMicrokernel`] by restating its [`RowDotOperand`]
    /// requirements onto [`DualContractGradOperand`].
    pub(crate) fn new_row_dot(
        hw: &Hardware,
        problem: &AttentionBackwardProblem,
        microkernel: PlaneRowDotMicrokernel,
        partitioning: Partitioning,
        grid: Grid,
    ) -> Self {
        let mut dot_vec = Vectorization::new();
        microkernel.vectorize(&(), &mut dot_vec);
        let mut vectorization = Vectorization::new();
        vectorization.restate(dot_vec, |op| match op {
            RowDotOperand::Lhs => Some(DualContractGradOperand::Out),
            RowDotOperand::Rhs => Some(DualContractGradOperand::OutGrad),
            RowDotOperand::Out => Some(DualContractGradOperand::RowDot),
        });
        let elements = problem.elements();
        for operand in DualContractGradOperand::ALL {
            vectorization.require(VectorRequirement::Aligned {
                operand,
                alignment: problem.elem_alignments.get(operand),
            });
            vectorization.require(VectorRequirement::Aligned {
                operand,
                alignment: ElemAlignment::at_start(
                    problem.start_bytes.get(operand),
                    elements.get(operand).size(),
                ),
            });
            if partitioning.overhangs(operand.innermost()) {
                vectorization.require(VectorRequirement::masked(
                    operand,
                    partitioning.space(),
                    operand.innermost(),
                ));
            }
        }
        let widths = elements
            .map(|operand, &element| vectorization.width(operand, |_| hw.vector_ceiling(element)));
        Self {
            microkernel,
            partitioning,
            widths,
            grid,
            shared_memory: (),
        }
    }

    /// Estimate for a [`PlaneRowDotMicrokernel`] launch.
    pub(crate) fn estimate_row_dot(
        &self,
        problem: &AttentionBackwardProblem,
        count: &WalkCount,
    ) -> KernelEstimate {
        let mut estimate = KernelEstimate::from(&self.grid);
        let item = RowDotWorkItem {
            row_dim: Q,
            reduce_dim: DV,
            unit_dim: Some(G),
            reduce_extent_count: problem.val_dim,
        };
        self.microkernel
            .estimate(&item, &(), self.grid.planes(), &mut estimate);
        count.count(problem, &mut estimate);
        estimate
    }
}

impl AttentionBackwardWalk<()> {
    /// The estimate of a cast running under this placement for `problem`: its grid, holding none
    /// of the shared memory the walk it runs under declares, a value a unit at a time on plain
    /// arithmetic, and the staging `count` states.
    pub(crate) fn cast_estimate(
        &self,
        problem: &AttentionBackwardProblem,
        count: &WalkCount,
    ) -> KernelEstimate {
        let mut estimate = KernelEstimate::from(&self.grid);
        estimate.cube.shared_memory = 0;
        estimate.work = Some(UnitWork {
            instruction: ArithmeticInstruction::Vector,
            registers: 1,
        });
        count.count(problem, &mut estimate);
        estimate
    }
}
