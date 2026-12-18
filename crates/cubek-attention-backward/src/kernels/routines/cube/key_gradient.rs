//! [`CubeStagedKeyGradientRoutine`]: the cube staged walk owned by the keys.

use super::{CubeStagedKeyWalkBlueprint, CubeStagedKeyWalkSettings, key_walk, key_walk_estimate};
use crate::kernels::{AttentionBackwardProblem, AttentionBackwardTensors, KeyGradientElement};
use cubecl::prelude::ComptimeOptionArgs;
use cubecl::tile::launch::Decline;
use cubecl::tile::launch::{Buffered, OutputArgs, StoredTileOperand};
use cubek_compose::{
    AttentionBackwardMicrokernel, CompositionBlueprint, KernelOperandsLaunch, MicrokernelNode,
    cube_composition_kernel,
};
use cubek_microkernel::attention::S;
use cubek_std::Hardware;
use cubek_std::microkernel::KernelEstimate;
use cubek_std::scope::Scope;

/// Every cube owns a box of keys of one key head and writes their gradient and their values',
/// over every query of every head of the group that sees them. It reads the queries' dot products
/// of the output with its gradient, which a walk owned by the queries wrote.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CubeStagedKeyGradientRoutine;

impl CubeStagedKeyGradientRoutine {
    /// The cubes take the keys of every key head, each walking every head of its group in turn.
    ///
    /// # Errors
    ///
    /// What the microkernel or the grid declines.
    pub fn prepare(
        &self,
        hw: &Hardware,
        problem: &AttentionBackwardProblem,
        settings: &CubeStagedKeyWalkSettings,
    ) -> Result<CubeStagedKeyWalkBlueprint, Decline> {
        key_walk(hw, problem, settings, |tiling| Ok(tiling.cubes(&[S])))
    }

    /// Its cubes' walk owned by the keys, writing the gradients
    /// ([`key_walk_count`](super::key_walk_count)).
    pub fn estimate(
        &self,
        problem: &AttentionBackwardProblem,
        walk: &CubeStagedKeyWalkBlueprint,
    ) -> KernelEstimate {
        key_walk_estimate(problem, walk, KeyGradientElement::Stored)
    }

    /// The cubes of `walk` writing `tensors`' keys' and values' gradients.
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
        walk: &CubeStagedKeyWalkBlueprint,
    ) -> Result<(), Decline> {
        let problem = tensors.problem();
        let binding = tensors.bind(walk)?;
        let operands = binding.operands;

        let composed = CompositionBlueprint::single(
            Scope::Cube,
            walk.partitioning.clone().all_dynamic(),
            MicrokernelNode::AttentionBackward(
                AttentionBackwardMicrokernel::CubeStagedKeyGradient {
                    microkernel: walk.microkernel,
                    pipelining: walk.shared_memory,
                    visibility: problem.visibility,
                    atomic_sum: false,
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
        // SAFETY: every operand is bound through the launcher, which masks the reads and writes
        // of a tile the problem's edge cuts short, and the kernel indexes no buffer but through
        // its tiles. Each plane writes only its own keys' and values' gradients, and each cube's
        // shared memory is its own.
        unsafe {
            cube_composition_kernel::launch_unchecked::<Buffered, StoredTileOperand>(
                tensors.client(),
                walk.grid.launch.cube_count.clone(),
                walk.grid.launch.cube_dim,
                1,
                kb_operands,
                ComptimeOptionArgs::None,
                OutputArgs::Tensor(operands.key_gradient.arg()),
                ComptimeOptionArgs::Some(operands.value_gradient.arg()),
                ComptimeOptionArgs::None,
                binding.launcher.partitioning_arg(),
                composed,
                [sum, problem.element, problem.element, problem.element],
            );
        }
        Ok(())
    }
}
