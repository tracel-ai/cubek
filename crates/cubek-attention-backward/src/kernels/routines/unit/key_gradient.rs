//! [`UnitKeyGradientRoutine`]: the unit walk owned by the keys.

use super::unit_cube;
use crate::kernels::{
    AttentionBackwardProblem, AttentionBackwardTensors, AttentionBackwardWalk, KeyGradientElement,
    WalkCount,
};
use core::num::NonZeroUsize;
use cubecl::prelude::ComptimeOptionArgs;
use cubecl::tile::Partitioning;
use cubecl::tile::launch::Decline;
use cubecl::tile::launch::{Buffered, OutputArgs, StoredTileOperand};
use cubecl::tile::space::ComputeScope;
use cubek_compose::{
    AttentionBackwardMicrokernel, CompositionBlueprint, KernelOperandsLaunch, MicrokernelNode,
    unit_composition_kernel,
};
use cubek_microkernel::attention::{B, KV, S};
use cubek_microkernel::attention_backward::key_gradient::unit::{
    UnitKeyGradientMicrokernel, UnitKeyGradientMicrokernelSettings,
};
use cubek_std::Hardware;
use cubek_std::microkernel::{KernelEstimate, Microkernel};
use cubek_std::routine::Grid;
use cubek_std::scope::Scope;

/// Every unit owns keys of one key head, taken in turn and on into the next head, and writes their
/// gradient and their values', over every query of the group's heads that sees them. It reads the
/// queries' dot products of the output with its gradient, which a walk owned by the queries wrote.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct UnitKeyGradientRoutine;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UnitKeyGradientRoutineSettings {
    pub microkernel: UnitKeyGradientMicrokernelSettings,
    /// Planes the launch groups its units in, a cube.
    pub planes: NonZeroUsize,
}

/// What [`UnitKeyGradientRoutine`] launches.
pub type UnitKeyGradientBlueprint = AttentionBackwardWalk<UnitKeyGradientMicrokernel>;

impl UnitKeyGradientRoutine {
    /// The units take the keys of every key head.
    ///
    /// # Errors
    ///
    /// What the microkernel or the grid declines.
    pub fn prepare(
        &self,
        hw: &Hardware,
        problem: &AttentionBackwardProblem,
        settings: &UnitKeyGradientRoutineSettings,
    ) -> Result<UnitKeyGradientBlueprint, Decline> {
        let microkernel =
            UnitKeyGradientMicrokernel::best(hw, &problem.work_item(), &settings.microkernel)?;
        let (cube, resources) = unit_cube(hw, settings.planes);
        let partitioning = Partitioning::new(
            problem.space(),
            microkernel.tiling().launch_units(&[S, B, KV], cube).build(),
        );
        let grid = Grid::new(hw, &partitioning, resources)?;
        Ok(AttentionBackwardWalk::new(
            hw,
            problem,
            microkernel,
            partitioning,
            grid,
            (),
        ))
    }

    /// Its units' walk owned by the keys (`WalkCount::key_walk`), a step of its microkernel's
    /// queries at a time, each unit reading every query of its group where it lies; its
    /// microkernel holds the work.
    pub fn estimate(
        &self,
        problem: &AttentionBackwardProblem,
        walk: &UnitKeyGradientBlueprint,
    ) -> KernelEstimate {
        let count = WalkCount::key_walk(
            problem,
            &walk.partitioning,
            ComputeScope::Unit,
            walk.microkernel.seq_q(),
            KeyGradientElement::Stored,
        );
        walk.estimate(problem, &count)
    }

    /// The units of `walk` writing `tensors`' keys' and values' gradients.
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
        walk: &UnitKeyGradientBlueprint,
    ) -> Result<(), Decline> {
        let problem = tensors.problem();
        let binding = tensors.bind(walk)?;
        let operands = binding.operands;

        let composed = CompositionBlueprint::single(
            Scope::Unit,
            walk.partitioning.clone().all_dynamic(),
            MicrokernelNode::AttentionBackward(AttentionBackwardMicrokernel::UnitKeyGradient {
                microkernel: walk.microkernel,
                visibility: problem.visibility,
            }),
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
        // its tiles. Each unit writes only its own keys' and values' gradients.
        unsafe {
            unit_composition_kernel::launch_unchecked::<Buffered, StoredTileOperand>(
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
                [sum, problem.element, problem.element, problem.element],
            );
        }
        Ok(())
    }
}
