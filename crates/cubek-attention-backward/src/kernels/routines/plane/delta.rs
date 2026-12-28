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
    AttentionBackwardMicrokernel, CompositionBlueprint, KernelOperandsLaunch,
    plane_composition_kernel,
};
use cubek_microkernel::dual_contract::{B, DV, G, KV, Q};
use cubek_microkernel::row_reduce::plane::dot::{
    PlaneRowDotMicrokernel, PlaneRowDotMicrokernelSettings, RowDotWorkItem,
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
    pub microkernel: PlaneRowDotMicrokernelSettings,
}

/// What [`PlaneDeltaRoutine`] launches.
pub type PlaneDeltaBlueprint = AttentionBackwardWalk<PlaneRowDotMicrokernel>;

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
        let item = RowDotWorkItem {
            row_dim: Q,
            reduce_dim: DV,
            unit_dim: Some(G),
            reduce_extent_count: problem.val_dim,
        };
        let microkernel = PlaneRowDotMicrokernel::best(hw, &item, &settings.microkernel)?;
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
        Ok(AttentionBackwardWalk::new_row_dot(
            hw,
            problem,
            microkernel,
            partitioning,
            grid,
        ))
    }

    /// Its planes' reads of the output and its gradient and writes of the dot products
    /// (`WalkCount::delta`); its microkernel holds the work.
    pub fn estimate(
        &self,
        problem: &AttentionBackwardProblem,
        walk: &PlaneDeltaBlueprint,
    ) -> KernelEstimate {
        walk.estimate_row_dot(problem, &WalkCount::delta(problem, &walk.partitioning))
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

        let composed = CompositionBlueprint::for_attention_backward(
            Scope::Plane,
            AttentionBackwardMicrokernel::PlaneDelta,
        );
        let sum = AttentionBackwardProblem::SUM;
        let kb_operands =
            KernelOperandsLaunch::two_inputs(operands.out.arg(), operands.out_grad.arg());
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
                OutputArgs::Tensor(operands.row_dot.arg()),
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
