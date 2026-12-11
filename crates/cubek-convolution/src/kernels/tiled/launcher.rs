use crate::kernels::tiled::{
    ConvDecline, ConvRoutine, ConvRoutineKind, ConvTensors, CubeStagedConvRoutine,
    routines::PlaneWindowConvRoutine,
};
use cubecl::tile::launch::Decline;
use cubek_std::Hardware;

/// Launches a convolution by the routine a [`ConvRoutineKind`] names.
#[derive(Debug, Clone, Copy)]
pub struct ConvLauncher {
    strategy: ConvRoutineKind,
}

impl ConvLauncher {
    pub fn new(strategy: ConvRoutineKind) -> Self {
        Self { strategy }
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
        let staged = matches!(self.strategy, ConvRoutineKind::CubeStaged(_));
        if staged && tensors.epilogue().is_some() {
            return Err(ConvDecline::EpilogueRoutine.into());
        }
        match self.strategy {
            ConvRoutineKind::CubeStaged(Some(pinned)) => {
                CubeStagedConvRoutine::launch_on(hw, tensors, &pinned)
            }
            ConvRoutineKind::CubeStaged(None) => {
                CubeStagedConvRoutine::launch_first_served(hw, tensors)
            }
            ConvRoutineKind::PlaneWindow(Some(pinned)) => {
                PlaneWindowConvRoutine::launch_on(hw, tensors, &pinned)
            }
            ConvRoutineKind::PlaneWindow(None) => {
                PlaneWindowConvRoutine::launch_first_served(hw, tensors)
            }
        }
    }
}
