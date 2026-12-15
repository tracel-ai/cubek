use crate::kernels::tiled::{
    ConvProblem, ConvRoutine, ConvRoutineKind, ConvTensors, CubeStagedConvRoutine,
    routines::{DenseRows, PlaneWindowConvRoutine},
};
use cubecl::tile::launch::Decline;
use cubek_std::Hardware;
use cubek_std::routine::Routine;

/// Launches a convolution by the routine a [`ConvRoutineKind`] names.
#[derive(Debug, Clone, Copy)]
pub struct ConvLauncher {
    strategy: ConvRoutineKind,
}

impl ConvLauncher {
    pub fn new(strategy: ConvRoutineKind) -> Self {
        Self { strategy }
    }

    /// Why [`launch`](Self::launch) would decline tensors stating `problem`, decided by the same
    /// preparation with nothing bound.
    ///
    /// # Assumptions
    ///
    /// `problem` is a forward's.
    ///
    /// # Errors
    ///
    /// Why the routine declines the convolution on `hw`.
    pub fn admit(&self, hw: &Hardware, problem: ConvProblem) -> Result<(), Decline> {
        if problem.forward_out_shape().contains(&0) {
            return Ok(());
        }
        match self.strategy {
            ConvRoutineKind::CubeStaged(Some(pinned)) => {
                CubeStagedConvRoutine::prepare_flattened(hw, problem, &pinned).map(drop)
            }
            ConvRoutineKind::CubeStaged(None) => {
                CubeStagedConvRoutine::prepare_first_served(hw, &problem).map(drop)
            }
            ConvRoutineKind::PlaneWindow => {
                PlaneWindowConvRoutine::<DenseRows>::prepare_first_served(hw, &problem).map(drop)
            }
        }
    }

    /// `tensors` launched on `hw` by the strategy's routine, at the setting it names or finds.
    /// Nothing is launched where the output is empty.
    ///
    /// # Assumptions
    ///
    /// `hw` describes the device of the tensors' client.
    ///
    /// # Errors
    ///
    /// Why the routine declines the convolution on `hw`.
    pub fn launch(&self, hw: &Hardware, tensors: ConvTensors) -> Result<(), Decline> {
        if tensors.is_empty() {
            return Ok(());
        }
        match self.strategy {
            ConvRoutineKind::CubeStaged(Some(pinned)) => {
                CubeStagedConvRoutine::launch_on(hw, tensors, &pinned)
            }
            ConvRoutineKind::CubeStaged(None) => {
                CubeStagedConvRoutine::launch_first_served(hw, tensors)
            }
            ConvRoutineKind::PlaneWindow => {
                PlaneWindowConvRoutine::<DenseRows>::launch_first_served(hw, tensors)
            }
        }
    }
}
