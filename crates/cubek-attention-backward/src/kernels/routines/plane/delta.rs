//! [`PlaneDeltaRoutine`]: each query's dot product of the output with its gradient, alone.

use crate::kernels::{
    AttentionBackwardProblem, AttentionBackwardTensors, AttentionBackwardWalk, WalkCount,
};
use cubecl::prelude::ComptimeOptionArgs;
use cubecl::tile::Partitioning;
use cubecl::tile::launch::Decline;
use cubecl::tile::launch::{Buffered, OutputArgs, StoredTileOperand};
use cubecl::tile::space::{CubeOrder, PlaneOrder};
use cubek_compose::{
    AttentionBackwardMicrokernel, CompositionBlueprint, KernelOperandsLaunch, MicrokernelNode,
    plane_composition_kernel,
};
use cubek_microkernel::attention::{B, G, KV, Q};
use cubek_microkernel::attention_backward::delta::plane::{
    PlaneDeltaMicrokernel, PlaneDeltaMicrokernelSettings,
};
use cubek_std::Hardware;
use cubek_std::microkernel::{KernelEstimate, Microkernel};
use cubek_std::routine::{CubeResources, Grid};
use cubek_std::scope::Scope;

/// Every plane owns a box of queries of one head, a plane a cube, and writes their dot product of
/// the output with its gradient: what a walk owned by the keys reads where no walk owned by the
/// queries ran.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PlaneDeltaRoutine;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneDeltaRoutineSettings {
    pub microkernel: PlaneDeltaMicrokernelSettings,
}

/// What [`PlaneDeltaRoutine`] launches.
pub type PlaneDeltaBlueprint = AttentionBackwardWalk<PlaneDeltaMicrokernel>;

impl PlaneDeltaRoutine {
    /// The planes take the queries of every head, a plane a cube.
    ///
    /// # Errors
    ///
    /// A device that commits to no plane width, and what the microkernel or the grid declines.
    pub fn prepare(
        &self,
        hw: &Hardware,
        problem: &AttentionBackwardProblem,
        settings: &PlaneDeltaRoutineSettings,
    ) -> Result<PlaneDeltaBlueprint, Decline> {
        let item = problem.work_item();
        let microkernel = PlaneDeltaMicrokernel::best(hw, &item, &settings.microkernel)?;
        let partitioning = Partitioning::new(
            problem.space(),
            microkernel
                .tiling(&item)
                .launch_planes(
                    &[Q, G, B, KV],
                    PlaneOrder::new(&[(Q, 1)], CubeOrder::RowMajor),
                )
                .build(),
        );
        let grid = Grid::new(
            hw,
            &partitioning,
            CubeResources {
                plane_width: hw.plane_dim()?,
                shared_memory: 0,
            },
        )?;
        Ok(AttentionBackwardWalk::new(
            hw,
            problem,
            microkernel,
            partitioning,
            grid,
            (),
        ))
    }

    /// Its planes' reads of the output and its gradient and writes of the dot products
    /// ([`WalkCount::delta`]); its microkernel holds the work.
    pub fn estimate(
        &self,
        problem: &AttentionBackwardProblem,
        walk: &PlaneDeltaBlueprint,
    ) -> KernelEstimate {
        walk.estimate(problem, &WalkCount::delta(problem, &walk.partitioning))
    }

    /// The planes of `walk` writing `tensors`' dot products of the output with its gradient.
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
        walk: &PlaneDeltaBlueprint,
    ) -> Result<(), Decline> {
        let binding = tensors.bind(walk)?;
        let operands = binding.operands;

        let composed = CompositionBlueprint::single(
            Scope::Plane,
            walk.partitioning.clone().all_dynamic(),
            MicrokernelNode::AttentionBackward(AttentionBackwardMicrokernel::PlaneDelta),
        );
        let sum = AttentionBackwardProblem::SUM;
        let kb_operands =
            KernelOperandsLaunch::two_inputs(operands.out.arg(), operands.out_gradient.arg());
        // SAFETY: every operand is bound through the launcher, which masks the reads and writes
        // of a tile the problem's edge cuts short, and the kernel indexes no buffer but through
        // its tiles. Each plane writes only its own queries' dot products.
        unsafe {
            plane_composition_kernel::launch_unchecked::<Buffered, StoredTileOperand>(
                tensors.client(),
                walk.grid.launch.cube_count.clone(),
                walk.grid.launch.cube_dim,
                1,
                kb_operands,
                ComptimeOptionArgs::None,
                OutputArgs::Tensor(operands.delta.arg()),
                ComptimeOptionArgs::None,
                ComptimeOptionArgs::None,
                binding.launcher.partitioning_arg(),
                composed,
                [sum, sum, sum, sum],
            );
        }
        Ok(())
    }
}
