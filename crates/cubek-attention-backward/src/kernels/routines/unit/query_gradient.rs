//! [`UnitQueryGradientRoutine`]: the unit walk owned by the queries.

use super::unit_cube;
use crate::kernels::{
    AttentionBackwardProblem, AttentionBackwardTensors, AttentionBackwardWalk, WalkCount,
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
use cubek_microkernel::attention::{B, G, KV, Q};
use cubek_microkernel::attention_backward::query_gradient::unit::{
    UnitQueryGradientMicrokernel, UnitQueryGradientMicrokernelSettings,
};
use cubek_std::Hardware;
use cubek_std::microkernel::{KernelEstimate, Microkernel};
use cubek_std::routine::Grid;
use cubek_std::scope::Scope;

/// Every unit owns queries of one head, taken in turn and on into the next head, and writes their
/// gradient and their dot product of the output with its gradient, over the keys they see.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct UnitQueryGradientRoutine;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UnitQueryGradientRoutineSettings {
    pub microkernel: UnitQueryGradientMicrokernelSettings,
    /// Planes the launch groups its units in, a cube.
    pub planes: NonZeroUsize,
}

/// What [`UnitQueryGradientRoutine`] launches.
pub type UnitQueryGradientBlueprint = AttentionBackwardWalk<UnitQueryGradientMicrokernel>;

impl UnitQueryGradientRoutine {
    /// The units take the queries of every head.
    ///
    /// # Errors
    ///
    /// What the microkernel or the grid declines.
    pub fn prepare(
        &self,
        hw: &Hardware,
        problem: &AttentionBackwardProblem,
        settings: &UnitQueryGradientRoutineSettings,
    ) -> Result<UnitQueryGradientBlueprint, Decline> {
        let microkernel =
            UnitQueryGradientMicrokernel::best(hw, &problem.work_item(), &settings.microkernel)?;
        let (cube, resources) = unit_cube(hw, settings.planes);
        let partitioning = Partitioning::new(
            problem.space(),
            microkernel
                .tiling()
                .launch_units(&[Q, G, B, KV], cube)
                .build(),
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

    /// Its units' walk owned by the queries (`WalkCount::query_walk`), a step of its
    /// microkernel's keys at a time, each unit reading every key and value where it lies; its
    /// microkernel holds the work.
    pub fn estimate(
        &self,
        problem: &AttentionBackwardProblem,
        walk: &UnitQueryGradientBlueprint,
    ) -> KernelEstimate {
        let count = WalkCount::query_walk(
            problem,
            &walk.partitioning,
            ComputeScope::Unit,
            walk.microkernel.seq_kv(),
        );
        walk.estimate(problem, &count)
    }

    /// The units of `walk` writing `tensors`' queries' gradient and their dot products.
    ///
    /// # Guarantees
    ///
    /// Nothing is launched where it errs: binding the tensors is its only fallible step.
    ///
    /// # Errors
    ///
    /// As [`AttentionBackwardLaunch::dispatch`](crate::kernels::AttentionBackwardLaunch::dispatch).
    pub fn dispatch(
        &self,
        tensors: &AttentionBackwardTensors,
        walk: &UnitQueryGradientBlueprint,
    ) -> Result<(), Decline> {
        let problem = tensors.problem();
        let binding = tensors.bind(walk)?;
        let operands = binding.operands;

        let composed = CompositionBlueprint::single(
            Scope::Unit,
            walk.partitioning.clone().all_dynamic(),
            MicrokernelNode::AttentionBackward(AttentionBackwardMicrokernel::UnitQueryGradient {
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
                operands.out.arg(),
                operands.out_gradient.arg(),
                operands.logsumexp.arg(),
            ],
            problem.seq_q as u32,
            problem.seq_kv as u32,
            tensors.scale(),
        );
        // SAFETY: every operand is bound through the launcher, which masks the reads and writes
        // of a tile the problem's edge cuts short, and the kernel indexes no buffer but through
        // its tiles. Each unit writes only its own queries' gradient and dot products.
        unsafe {
            unit_composition_kernel::launch_unchecked::<Buffered, StoredTileOperand>(
                tensors.client(),
                walk.grid.launch.cube_count.clone(),
                walk.grid.launch.cube_dim,
                1,
                kb_operands,
                ComptimeOptionArgs::None,
                OutputArgs::Tensor(operands.query_gradient.arg()),
                ComptimeOptionArgs::Some(Box::new(operands.delta.arg())),
                ComptimeOptionArgs::None,
                binding.launcher.partitioning_arg(),
                composed,
                [sum, problem.element, problem.element, problem.element],
            );
        }
        Ok(())
    }
}
