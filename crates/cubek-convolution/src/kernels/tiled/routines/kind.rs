use crate::kernels::tiled::{
    ConvLauncher, ConvTensors, CubeStagedConvSettings, routines::PlaneWindowConvSettings,
};
use cubecl::tile::launch::Decline;
use cubek_std::Hardware;

/// The routines a caller names, each at a setting or at the first of its own that serves. None
/// measures: a caller that does races every
/// [`CubeStagedConvCandidate`](crate::kernels::tiled::CubeStagedConvCandidate) the device lists.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ConvRoutineKind {
    /// `CubeStagedConvRoutine` at the setting named, or at the first of its unflattened settings
    /// that serves the convolution where none is: a flattened setting declines
    /// `FlattenElsewhere` there, so it is never chosen.
    CubeStaged(Option<CubeStagedConvSettings>),
    /// `PlaneWindowConvRoutine` at the setting named, or at the first of its settings that serves
    /// the convolution where none is.
    PlaneWindow(Option<PlaneWindowConvSettings>),
}

impl core::fmt::Display for ConvRoutineKind {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::CubeStaged(None) => write!(f, "cube_staged"),
            Self::CubeStaged(Some(settings)) => write!(f, "cube_staged_{settings}"),
            Self::PlaneWindow(None) => write!(f, "plane_window"),
            Self::PlaneWindow(Some(settings)) => write!(f, "plane_window_{settings}"),
        }
    }
}

impl ConvRoutineKind {
    /// `tensors` launched on `hw` by this routine, at the setting it names or finds. Nothing is
    /// launched where the output is empty.
    ///
    /// # Assumptions
    ///
    /// `hw` describes the device of the tensors' client.
    ///
    /// # Errors
    ///
    /// Why the routine declines the convolution on `hw`.
    pub fn launch_on(&self, hw: &Hardware, tensors: ConvTensors) -> Result<(), Decline> {
        ConvLauncher::new(*self).launch(hw, tensors)
    }
}
