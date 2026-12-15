use crate::kernels::tiled::{
    ConvForwardStatement, ConvLauncher, ConvTensors, CubeStagedConvSettings,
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
    /// `PlaneWindowConvRoutine` at the first of its settings that serves the convolution.
    PlaneWindow,
}

impl core::fmt::Display for ConvRoutineKind {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::CubeStaged(None) => write!(f, "cube_staged"),
            Self::CubeStaged(Some(settings)) => write!(f, "cube_staged_{settings}"),
            Self::PlaneWindow => write!(f, "plane_window"),
        }
    }
}

impl ConvRoutineKind {
    /// Whether this routine runs the forward `statement` states on `hw`, decided without a
    /// buffer, nothing launched.
    ///
    /// # Guarantees
    ///
    /// The answer agrees with every decline made while stating [`ConvTensors`] over dense tensors
    /// of `statement` and preparing their launch by [`launch_on`](Self::launch_on). A device can
    /// still refuse an admitted launch as it binds the tensors.
    ///
    /// # Errors
    ///
    /// Why the statement is no convolution, or why the routine declines it on `hw`.
    pub fn admit(&self, hw: &Hardware, statement: &ConvForwardStatement) -> Result<(), Decline> {
        ConvLauncher::new(*self).admit(hw, statement.problem()?)
    }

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
