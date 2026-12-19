//! [`CastQueryGradientRoutine`], and the sum it reads.

use crate::kernels::{
    AttentionBackwardProblem, AttentionBackwardTensors, AttentionBackwardWalk, WalkCount,
};
use cubecl::prelude::ComptimeOptionArgs;
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::Decline;
use cubecl::tile::launch::{Buffered, OutputArgs, StoredTileOperand};
use cubecl::tile::space::ComputeScope;
use cubek_compose::{
    AttentionBackwardMicrokernel, CompositionBlueprint, KernelOperandsLaunch, MicrokernelNode,
    plane_composition_kernel,
};
use cubek_microkernel::attention_backward::AttentionBackwardOperand;
use cubek_std::Hardware;
use cubek_std::microkernel::KernelEstimate;
use cubek_std::scope::Scope;
use cubek_std::tensor::PlainTensor;

/// The queries' gradient, summed in `f32` by every cube that owns keys those queries see: what
/// the hypercube walks add into.
#[derive(Debug, Clone)]
pub struct QueryGradientSum(pub(crate) PlainTensor);

impl QueryGradientSum {
    /// The sum at zero, as every cube adds into it.
    pub(crate) fn zeros(tensors: &AttentionBackwardTensors) -> Self {
        let problem = tensors.problem();
        Self(PlainTensor::from_handle(TensorHandle::zeros(
            tensors.client(),
            [
                problem.batch,
                problem.num_kv_heads * problem.group,
                problem.seq_q,
                problem.head_dim,
            ],
            AttentionBackwardProblem::SUM,
        )))
    }
}

/// Every plane casts its queries' gradient out of the [`QueryGradientSum`]. It runs under the
/// planes of a walk owned by the queries, the delta routine's.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CastQueryGradientRoutine;

/// What [`CastQueryGradientRoutine`] launches: the placement of the walk it runs under.
pub type CastQueryGradientBlueprint = AttentionBackwardWalk<()>;

impl CastQueryGradientRoutine {
    /// The cast under `queries`' planes, the gradient and the sum bound at one width, which the
    /// sum's element must allow too.
    pub fn prepare<M, SM>(
        &self,
        hw: &Hardware,
        queries: &AttentionBackwardWalk<M, SM>,
    ) -> CastQueryGradientBlueprint {
        let mut walk = queries.placement();
        let sum_ceiling = hw.vector_ceiling(AttentionBackwardProblem::SUM);
        walk.widths = walk.widths.map(|operand, &width| match operand {
            AttentionBackwardOperand::QueryGradient => width.min(sum_ceiling),
            _ => width,
        });
        walk
    }

    /// Every plane's cast of its queries' gradient out of the sum ([`WalkCount::cast`]).
    pub fn estimate(
        &self,
        problem: &AttentionBackwardProblem,
        walk: &CastQueryGradientBlueprint,
    ) -> KernelEstimate {
        let count = WalkCount::cast(
            problem,
            WalkCount::owners(&walk.partitioning, ComputeScope::Plane),
            &[AttentionBackwardOperand::QueryGradient],
        );
        walk.cast_estimate(problem, &count)
    }

    /// Every plane of `walk` casting its queries' gradient out of `sum` into the gradient of
    /// `tensors`.
    ///
    /// # Guarantees
    ///
    /// As [`UnitQueryGradientRoutine::dispatch`](crate::kernels::UnitQueryGradientRoutine::dispatch).
    ///
    /// # Errors
    ///
    /// As [`AttentionBackwardLaunch::dispatch`](crate::kernels::AttentionBackwardLaunch::dispatch).
    pub fn dispatch(
        &self,
        tensors: &AttentionBackwardTensors,
        walk: &CastQueryGradientBlueprint,
        sum: &QueryGradientSum,
    ) -> Result<(), Decline> {
        let binding = tensors.bind(walk)?;
        let sum = tensors.bind_beside(
            &binding,
            walk,
            &sum.0,
            AttentionBackwardOperand::QueryGradient,
        )?;

        let composed = CompositionBlueprint::single(
            Scope::Plane,
            walk.partitioning.clone().all_dynamic(),
            MicrokernelNode::AttentionBackward(
                AttentionBackwardMicrokernel::PlaneCastQueryGradient,
            ),
        );
        let sum_elem = AttentionBackwardProblem::SUM;
        let out_elem = tensors.problem().element;
        let kb_operands = KernelOperandsLaunch::one_input(sum.arg());
        // SAFETY: every operand is bound through the launcher, which masks the reads and writes
        // of a tile the problem's edge cuts short, and the kernel indexes no buffer but through
        // its tiles. Each plane writes only its own queries' gradient, out of the sum the
        // launches before finished adding into, which the launches' order sees done.
        unsafe {
            plane_composition_kernel::launch_unchecked::<Buffered, StoredTileOperand>(
                tensors.client(),
                walk.grid.launch.cube_count.clone(),
                walk.grid.launch.cube_dim,
                1,
                kb_operands,
                ComptimeOptionArgs::None,
                OutputArgs::Tensor(binding.operands.query_gradient.arg()),
                ComptimeOptionArgs::None,
                ComptimeOptionArgs::None,
                binding.launcher.partitioning_arg(),
                composed,
                [sum_elem, sum_elem, sum_elem, out_elem],
            );
        }
        Ok(())
    }
}
