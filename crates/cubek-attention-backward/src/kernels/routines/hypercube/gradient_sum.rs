//! [`HypercubeGradientSumRoutine`]: the hypercube walk, the heads of a group apart: every gradient
//! as a sum.

use super::{HypercubeKeyWalkBlueprint, HypercubeKeyWalkSettings, key_walk, key_walk_estimate};
use crate::kernels::routines::heads_apart::cubes_with_heads_apart;
use crate::kernels::{
    AttentionBackwardProblem, AttentionBackwardTensors, KeyGradientElement, KeyGradientSums,
    QueryGradientSum,
};
use cubecl::prelude::ComptimeOptionArgs;
use cubecl::tile::launch::Decline;
use cubecl::tile::launch::{Buffered, StoredTileOperand};
use cubek_compose::{
    AttentionBackwardMicrokernel, CompositionBlueprint, KernelOperandsLaunch, MicrokernelNode,
    RawOutputsLaunch, hypercube_composition_kernel,
};
use cubek_microkernel::attention_backward::AttentionBackwardOperand;
use cubek_std::Hardware;
use cubek_std::microkernel::KernelEstimate;
use cubek_std::scope::Scope;

/// [`HypercubeKeyGradientQuerySumRoutine`](super::HypercubeKeyGradientQuerySumRoutine) with the heads of a group
/// split over cubes: every cube walks one head and adds its part of the keys' and values'
/// gradients into the [`KeyGradientSums`] too, which every cube of the group adds into. It writes
/// no gradient: cast routines do, once every cube is done.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HypercubeGradientSumRoutine;

impl HypercubeGradientSumRoutine {
    /// The cubes take the keys of every key head and each head of its group.
    ///
    /// # Errors
    ///
    /// [`ATTENTION_BACKWARD_NO_ATOMIC_ADD`](super::ATTENTION_BACKWARD_NO_ATOMIC_ADD) on a device
    /// without `f32` atomic adds, a group of one head, which has no heads to set apart, and what
    /// the microkernel or the grid declines.
    pub fn prepare(
        &self,
        hw: &Hardware,
        problem: &AttentionBackwardProblem,
        settings: &HypercubeKeyWalkSettings,
    ) -> Result<HypercubeKeyWalkBlueprint, Decline> {
        Ok(key_walk(hw, problem, settings, |tiling| {
            cubes_with_heads_apart(tiling, problem.group)
        })?
        .cap_sum_widths(
            hw,
            &[
                AttentionBackwardOperand::KeyGradient,
                AttentionBackwardOperand::ValueGradient,
            ],
        ))
    }

    /// Its cubes' walk owned by the keys, one head a cube, adding every gradient into its sum
    /// ([`key_walk_estimate`]).
    pub fn estimate(
        &self,
        problem: &AttentionBackwardProblem,
        walk: &HypercubeKeyWalkBlueprint,
    ) -> KernelEstimate {
        key_walk_estimate(problem, walk, KeyGradientElement::Summed)
    }

    /// The cubes of `walk` adding their parts of the keys' and values' gradients into `key_sums`,
    /// and of the queries' into `query_sum`.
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
        walk: &HypercubeKeyWalkBlueprint,
        key_sums: &KeyGradientSums,
        query_sum: &QueryGradientSum,
    ) -> Result<(), Decline> {
        let problem = tensors.problem();
        let binding = tensors.bind(walk)?;
        let bind_sum = |tensor, operand| tensors.bind_beside(&binding, walk, tensor, operand);
        let key_summed = bind_sum(&key_sums.key, AttentionBackwardOperand::KeyGradient)?;
        let value_summed = bind_sum(&key_sums.value, AttentionBackwardOperand::ValueGradient)?;
        let query_summed = bind_sum(&query_sum.0, AttentionBackwardOperand::QueryGradient)?;
        let operands = binding.operands;

        let composed = CompositionBlueprint::single(
            Scope::Hypercube,
            walk.partitioning.clone().all_dynamic(),
            MicrokernelNode::AttentionBackward(
                AttentionBackwardMicrokernel::HypercubeKeyGradient {
                    microkernel: walk.microkernel,
                    pipelining: walk.shared_memory,
                    visibility: problem.visibility,
                    atomic_kv: true,
                },
            ),
        );
        let sum = AttentionBackwardProblem::SUM;
        let kb_operands = KernelOperandsLaunch::six_inputs_with_scalars(
            [
                operands.query.arg(),
                operands.key.arg(),
                operands.value.arg(),
                operands.out_gradient.arg(),
                operands.logsumexp.arg(),
                operands.delta.arg(),
            ],
            problem.seq_q as u32,
            problem.seq_kv as u32,
            tensors.scale(),
        );
        let raw_out = RawOutputsLaunch::two_atomics(
            value_summed.atomic::<f32>(),
            query_summed.atomic::<f32>(),
        );
        // SAFETY: every operand is bound through the launcher, which masks the reads and writes
        // of a tile the problem's edge cuts short, and the kernel indexes no buffer but through
        // its tiles. Each plane only adds into its own keys' and values' sums and the query's
        // gradient's sum, atomically; each cube's shared memory is its own.
        unsafe {
            hypercube_composition_kernel::launch_unchecked::<Buffered, StoredTileOperand>(
                tensors.client(),
                walk.grid.launch.cube_count.clone(),
                walk.grid.launch.cube_dim,
                1,
                kb_operands,
                ComptimeOptionArgs::None,
                key_summed.atomic(),
                ComptimeOptionArgs::None,
                ComptimeOptionArgs::None,
                ComptimeOptionArgs::Some(raw_out),
                ComptimeOptionArgs::None,
                ComptimeOptionArgs::None,
                binding.launcher.partitioning_arg(),
                composed,
                [sum, problem.element, problem.element, sum],
            );
        }
        Ok(())
    }
}
