//! [`CastKeyGradientRoutine`], and the sums it reads.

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
use cubek_microkernel::attention::G;
use cubek_microkernel::attention_backward::AttentionBackwardOperand;
use cubek_std::microkernel::KernelEstimate;
use cubek_std::scope::Scope;
use cubek_std::tensor::PlainTensor;

/// The keys' and the values' gradients, summed in `f32` by every cube of a group, each holding
/// fewer heads than the group's: what a walk owned by the keys with its heads apart adds into.
#[derive(Debug, Clone)]
pub struct KeyGradientSums {
    pub(crate) key: PlainTensor,
    pub(crate) value: PlainTensor,
}

impl KeyGradientSums {
    /// Both sums at zero, as every cube of a group adds into them.
    pub(crate) fn zeros(tensors: &AttentionBackwardTensors) -> Self {
        let problem = tensors.problem();
        let sum = |width: usize| {
            PlainTensor::from_handle(TensorHandle::zeros(
                tensors.client(),
                [problem.batch, problem.num_kv_heads, problem.seq_kv, width],
                AttentionBackwardProblem::SUM,
            ))
        };
        Self {
            key: sum(problem.head_dim),
            value: sum(problem.val_dim),
        }
    }
}

/// Every plane of the cubes on a group's first head casts its keys' and values' gradients out of
/// the [`KeyGradientSums`]: the other cubes of the group cover the same keys. It runs under the
/// planes of the walk that added into the sums.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CastKeyGradientRoutine;

/// What [`CastKeyGradientRoutine`] launches: the summing walk's placement.
pub type CastKeyGradientBlueprint = AttentionBackwardWalk<()>;

impl CastKeyGradientRoutine {
    /// The cast under `summed`'s planes, at its widths.
    pub fn prepare<M, SM>(
        &self,
        summed: &AttentionBackwardWalk<M, SM>,
    ) -> CastKeyGradientBlueprint {
        summed.placement()
    }

    /// The cast of the keys' and values' gradients out of their sums (`WalkCount::cast`) by the
    /// cubes on a group's first head; the summing walk's other cubes cast nothing.
    pub fn estimate(
        &self,
        problem: &AttentionBackwardProblem,
        walk: &CastKeyGradientBlueprint,
    ) -> KernelEstimate {
        let (owner, owners) = WalkCount::owners(&walk.partitioning, ComputeScope::Cube);
        let heads_apart = problem.group.div_ceil(owner.extent(G).max(1)) as u64;
        let count = WalkCount::cast(
            problem,
            (owner, owners / heads_apart),
            &[
                AttentionBackwardOperand::KeyGradient,
                AttentionBackwardOperand::ValueGradient,
            ],
        );
        walk.cast_estimate(problem, &count)
    }

    /// Every plane of `walk` casting its keys' and values' gradients out of `sums` into the
    /// gradients of `tensors`.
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
        walk: &CastKeyGradientBlueprint,
        sums: &KeyGradientSums,
    ) -> Result<(), Decline> {
        let binding = tensors.bind(walk)?;
        let (key_sum, value_sum) = (
            tensors.bind_beside(
                &binding,
                walk,
                &sums.key,
                AttentionBackwardOperand::KeyGradient,
            )?,
            tensors.bind_beside(
                &binding,
                walk,
                &sums.value,
                AttentionBackwardOperand::ValueGradient,
            )?,
        );
        let operands = binding.operands;

        let composed = CompositionBlueprint::single(
            Scope::Plane,
            walk.partitioning.clone().all_dynamic(),
            MicrokernelNode::AttentionBackward(AttentionBackwardMicrokernel::PlaneCastKeyGradient),
        );
        let sum_elem = AttentionBackwardProblem::SUM;
        let out_elem = tensors.problem().element;
        let kb_operands = KernelOperandsLaunch::two_inputs(key_sum.arg(), value_sum.arg());
        // SAFETY: every operand is bound through the launcher, which masks the reads and writes
        // of a tile the problem's edge cuts short, and the kernel indexes no buffer but through
        // its tiles. Each plane of the cubes on a group's first head writes only its own keys'
        // and values' gradients, out of sums the launch before finished adding into, which the
        // launches' order sees done.
        unsafe {
            plane_composition_kernel::launch_unchecked::<Buffered, StoredTileOperand>(
                tensors.client(),
                walk.grid.launch.cube_count.clone(),
                walk.grid.launch.cube_dim,
                1,
                kb_operands,
                ComptimeOptionArgs::None,
                OutputArgs::Tensor(operands.key_gradient.arg()),
                ComptimeOptionArgs::Some(Box::new(operands.value_gradient.arg())),
                ComptimeOptionArgs::None,
                binding.launcher.partitioning_arg(),
                composed,
                [sum_elem, sum_elem, sum_elem, out_elem],
            );
        }
        Ok(())
    }
}
