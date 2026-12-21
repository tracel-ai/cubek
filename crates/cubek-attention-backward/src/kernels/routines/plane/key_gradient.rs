//! [`PlaneFragmentKeyGradientRoutine`]: the plane walk owned by the keys.

use super::PlaneFragmentAttentionBackwardSharedMemory;
use crate::kernels::{
    AttentionBackwardProblem, AttentionBackwardTensors, AttentionBackwardWalk, KeyGradientElement,
    WalkCount, WalkSharing, WalkStages,
};
use core::num::NonZeroUsize;
use cubecl::prelude::ComptimeOptionArgs;
use cubecl::tile::Partitioning;
use cubecl::tile::launch::Decline;
use cubecl::tile::launch::{Buffered, OutputArgs, StoredTileOperand};
use cubecl::tile::space::{ComputeScope, CubeOrder, PlaneOrder};
use cubecl::tile::stage::Pipelining;
use cubek_compose::{
    AttentionBackwardMicrokernel, CompositionBlueprint, KernelOperandsLaunch, MicrokernelNode,
    plane_composition_kernel,
};
use cubek_microkernel::attention::{B, KV, Q, S};
use cubek_microkernel::attention_backward::key_gradient::plane::{
    PlaneKeyGradientMicrokernel, PlaneKeyGradientMicrokernelSettings,
};
use cubek_std::Hardware;
use cubek_std::microkernel::{KernelEstimate, Microkernel};
use cubek_std::scope::Scope;

/// Every plane owns a box of keys of one key head and writes their gradient and their values',
/// over every query of the group's heads that sees them. It reads the queries' dot products of
/// the output with its gradient, which a walk owned by the queries wrote. The launch groups its
/// planes in cubes along the keys of one key head, and every plane of a cube stages the same
/// queries.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PlaneFragmentKeyGradientRoutine;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneFragmentKeyGradientRoutineSettings {
    pub microkernel: PlaneKeyGradientMicrokernelSettings,
    /// Planes the launch groups in one cube.
    pub planes: NonZeroUsize,
    /// How a plane holds its stages.
    pub pipelining: Pipelining,
}

/// What [`PlaneFragmentKeyGradientRoutine`] launches.
pub type PlaneFragmentKeyGradientBlueprint =
    AttentionBackwardWalk<PlaneKeyGradientMicrokernel, PlaneFragmentAttentionBackwardSharedMemory>;

impl PlaneFragmentKeyGradientRoutine {
    /// As [`PlaneFragmentQueryGradientRoutine`](super::PlaneFragmentQueryGradientRoutine)'s
    /// planes, over the keys of every key head.
    ///
    /// # Errors
    ///
    /// What the microkernel or the grid declines.
    pub fn prepare(
        &self,
        hw: &Hardware,
        problem: &AttentionBackwardProblem,
        settings: &PlaneFragmentKeyGradientRoutineSettings,
    ) -> Result<PlaneFragmentKeyGradientBlueprint, Decline> {
        let item = problem.work_item();
        let microkernel = PlaneKeyGradientMicrokernel::best(hw, &item, &settings.microkernel)?;
        let planes = settings.planes.get();
        let partitioning = Partitioning::new(
            problem.space(),
            microkernel
                .tiling()
                .launch_planes(
                    &[S, B, KV],
                    PlaneOrder::new(&[(S, planes)], CubeOrder::RowMajor),
                )
                .build(),
        );
        let (grid, ring) = WalkStages {
            stage: problem.stage(Q, microkernel.seq_q()),
            pipelining: settings.pipelining,
            copies: planes,
            window_bytes: microkernel.window_bytes(&item),
            body_bytes: 0,
        }
        .grid(hw, &partitioning)?;
        Ok(AttentionBackwardWalk::new(
            hw,
            problem,
            microkernel,
            partitioning,
            grid,
            PlaneFragmentAttentionBackwardSharedMemory {
                pipelining: ring,
                planes,
            },
        ))
    }

    /// Its planes' walk owned by the keys (`WalkCount::key_walk`), each plane staging its own
    /// queries and output's gradient on its ring and reading them alone, beside its windows; its
    /// microkernel holds the work.
    pub fn estimate(
        &self,
        problem: &AttentionBackwardProblem,
        walk: &PlaneFragmentKeyGradientBlueprint,
    ) -> KernelEstimate {
        let microkernel = &walk.microkernel;
        let count = WalkCount::key_walk(
            problem,
            &walk.partitioning,
            ComputeScope::Plane,
            microkernel.seq_q(),
            KeyGradientElement::Stored,
        )
        .staged(
            &walk.shared_memory.pipelining,
            WalkSharing::key_walk(1, microkernel.walk_bytes(&problem.work_item())),
        );
        walk.estimate(problem, &count)
    }

    /// The planes of `walk` writing `tensors`' keys' and values' gradients.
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
        walk: &PlaneFragmentKeyGradientBlueprint,
    ) -> Result<(), Decline> {
        let problem = tensors.problem();
        let binding = tensors.bind(walk)?;
        let operands = binding.operands;

        let composed = CompositionBlueprint::single(
            Scope::Plane,
            walk.partitioning.clone().all_dynamic(),
            MicrokernelNode::AttentionBackward(
                AttentionBackwardMicrokernel::PlaneFragmentKeyGradient {
                    microkernel: walk.microkernel,
                    pipelining: walk.shared_memory.pipelining,
                    plane_count: walk.shared_memory.planes,
                    visibility: problem.visibility,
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
        // its tiles. Each plane writes only its own keys' and values' gradients, and its shared
        // memory is its own.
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
                [sum, problem.element, problem.element, problem.element],
            );
        }
        Ok(())
    }
}
