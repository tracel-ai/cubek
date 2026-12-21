//! [`PlaneFragmentQueryGradientRoutine`]: the plane walk owned by the queries.

use super::PlaneFragmentAttentionBackwardSharedMemory;
use crate::kernels::{
    AttentionBackwardProblem, AttentionBackwardTensors, AttentionBackwardWalk, WalkCount,
    WalkSharing, WalkStages,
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
use cubek_microkernel::attention::{B, G, KV, Q, S};
use cubek_microkernel::attention_backward::query_gradient::plane::{
    PlaneQueryGradientMicrokernel, PlaneQueryGradientMicrokernelSettings,
};
use cubek_std::Hardware;
use cubek_std::microkernel::{KernelEstimate, Microkernel};
use cubek_std::scope::Scope;

/// Every plane owns a box of queries of one head and writes their gradient and their dot product
/// of the output with its gradient, over the keys they see. The launch groups its planes in cubes
/// along the queries of one head, and every plane of a cube stages the same keys and values.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PlaneFragmentQueryGradientRoutine;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneFragmentQueryGradientRoutineSettings {
    pub microkernel: PlaneQueryGradientMicrokernelSettings,
    /// Planes the launch groups in one cube.
    pub planes: NonZeroUsize,
    /// How a plane holds its stages.
    pub pipelining: Pipelining,
}

/// What [`PlaneFragmentQueryGradientRoutine`] launches.
pub type PlaneFragmentQueryGradientBlueprint = AttentionBackwardWalk<
    PlaneQueryGradientMicrokernel,
    PlaneFragmentAttentionBackwardSharedMemory,
>;

impl PlaneFragmentQueryGradientRoutine {
    /// A plane is as many units as the device issues its matrix instruction on, and it walks its
    /// own stages below the planes' level, so each holds its own copy. The planes take the queries
    /// of every head.
    ///
    /// # Errors
    ///
    /// What the microkernel or the grid declines.
    pub fn prepare(
        &self,
        hw: &Hardware,
        problem: &AttentionBackwardProblem,
        settings: &PlaneFragmentQueryGradientRoutineSettings,
    ) -> Result<PlaneFragmentQueryGradientBlueprint, Decline> {
        let item = problem.work_item();
        let microkernel = PlaneQueryGradientMicrokernel::best(hw, &item, &settings.microkernel)?;
        let planes = settings.planes.get();
        let partitioning = Partitioning::new(
            problem.space(),
            microkernel
                .tiling()
                .launch_planes(
                    &[Q, G, B, KV],
                    PlaneOrder::new(&[(Q, planes)], CubeOrder::RowMajor),
                )
                .build(),
        );
        let (grid, ring) = WalkStages {
            stage: problem.stage(S, microkernel.seq_kv()),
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

    /// Its planes' walk owned by the queries (`WalkCount::query_walk`), each plane staging its
    /// own keys and values on its ring and reading them alone, beside its windows; its
    /// microkernel holds the work.
    pub fn estimate(
        &self,
        problem: &AttentionBackwardProblem,
        walk: &PlaneFragmentQueryGradientBlueprint,
    ) -> KernelEstimate {
        let microkernel = &walk.microkernel;
        let count = WalkCount::query_walk(
            problem,
            &walk.partitioning,
            ComputeScope::Plane,
            microkernel.seq_kv(),
        )
        .staged(
            &walk.shared_memory.pipelining,
            WalkSharing::query_walk(1, microkernel.walk_bytes(&problem.work_item())),
        );
        walk.estimate(problem, &count)
    }

    /// The planes of `walk` writing `tensors`' queries' gradient and their dot products.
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
        walk: &PlaneFragmentQueryGradientBlueprint,
    ) -> Result<(), Decline> {
        let problem = tensors.problem();
        let binding = tensors.bind(walk)?;
        let operands = binding.operands;

        let composed = CompositionBlueprint::single(
            Scope::Plane,
            walk.partitioning.clone().all_dynamic(),
            MicrokernelNode::AttentionBackward(
                AttentionBackwardMicrokernel::PlaneFragmentQueryGradient {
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
        // its tiles. Each plane writes only its own queries' gradient and dot products, and its
        // shared memory is its own.
        unsafe {
            plane_composition_kernel::launch_unchecked::<Buffered, StoredTileOperand>(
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
