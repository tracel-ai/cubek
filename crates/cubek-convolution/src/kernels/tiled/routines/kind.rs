use crate::kernels::tiled::{
    ConvLauncher, ConvTensors, CubeStagedConvSettings, CubeUnitsConvSettings,
};
use core::num::NonZeroUsize;
use cubecl::tile::launch::Decline;
use cubecl::tile::space::CubeOrder;
use cubek_compose::settings::{
    PlaneCompositionSettings, PlaneContractSettings, PlaneStageSettings, ScopeSettings,
};
use cubek_microkernel::matmul::cube::MatmulPlaneLayout;
use cubek_std::Hardware;

/// The routines a caller names, each at a setting or at the first of its own that serves. None
/// measures: a caller that does races the
/// settings a device lists: every
/// [`CubeStagedConvCandidate`](crate::kernels::tiled::CubeStagedConvCandidate), every
/// [`CubeUnitsConvSettings`] and every [`SplitWeightGrad`](crate::kernels::tiled::SplitWeightGrad).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ConvRoutineKind {
    /// `CubeStagedConvRoutine` at the setting named, or at the first of its unflattened settings
    /// that serves the convolution where none is: a flattened setting declines
    /// `FlattenElsewhere` there, so it is never chosen.
    CubeStaged(Option<CubeStagedConvSettings>),
    /// The units' registers out of shared memory, at the setting named or at the first of its own
    /// that serves the convolution, the batch and the output positions flattened where they can
    /// be.
    CubeUnits(Option<CubeUnitsConvSettings>),
    /// `PlaneWindowConvRoutine` at the first of its settings that serves the convolution.
    PlaneWindow,
}

impl core::fmt::Display for ConvRoutineKind {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::CubeStaged(None) => write!(f, "cube_staged"),
            Self::CubeStaged(Some(settings)) => write!(f, "cube_staged_{settings}"),
            Self::CubeUnits(None) => write!(f, "cube_units"),
            Self::CubeUnits(Some(settings)) => write!(f, "cube_units_{settings}"),
            Self::PlaneWindow => write!(f, "plane_window"),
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

impl ConvRoutineKind {
    /// Default plane-window convolution [`ScopeSettings`] for `hw` (largest register block, then
    /// one-cell fallback).
    pub(crate) fn plane_window_scope_settings(hw: &Hardware) -> Vec<ScopeSettings> {
        let planes = MatmulPlaneLayout::new(hw.full_cube_planes(), 1);
        let blocks_per_plane_count = NonZeroUsize::new(32).unwrap();
        [false, true]
            .into_iter()
            .map(|one_cell_block| {
                ScopeSettings::Plane(PlaneCompositionSettings {
                    planes_per_cube_count: planes.count() as u32,
                    stage: Some(PlaneStageSettings::Contract(PlaneContractSettings {
                        one_cell_block,
                        planes,
                        blocks_per_plane_count,
                        cube_order: CubeOrder::SwizzleRow(4),
                    })),
                    ..PlaneCompositionSettings::DEFAULT
                })
            })
            .collect()
    }
}
