use crate::kernels::tiled::{CubeStagedConvSettings, PlaneWindowConvSettings};

/// The settings of one convolution routine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ConvRoutineSettings {
    CubeStaged(CubeStagedConvSettings),
    PlaneWindow(PlaneWindowConvSettings),
}

impl core::fmt::Display for ConvRoutineSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::CubeStaged(settings) => settings.fmt(f),
            Self::PlaneWindow(settings) => settings.fmt(f),
        }
    }
}
