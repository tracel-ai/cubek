//! Pure data enum identifying any of the matmul routines and its settings.

use crate::kernels::{
    CubeShuffleMatmulRoutineSettings, CubeStagedFillerMatmulRoutineSettings,
    CubeStagedIntegerMatmulRoutineSettings, CubeStagedMatmulRoutineSettings,
    CubeStagedRegistersMatmulRoutineSettings, CubeStagedTmaStoredMatmulRoutineSettings,
    CubeStagedWgmmaMatmulRoutineSettings, HypercubeLastArrivalMatmulRoutineSettings,
    HypercubeShuffleLastArrivalMatmulRoutineSettings, PlaneShuffleMatmulRoutineSettings,
    UnitRegistersMatmulRoutineSettings, UnitWholeKMatmulRoutineSettings,
};

/// A matmul routine paired with its configuration settings.
///
/// Pure data identifying a measured winner or explicit routine configuration; launching lives on
/// [`Matmul`](crate::Matmul) and [`MatmulCandidate`](crate::kernels::MatmulCandidate).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MatmulRoutineSettings {
    UnitRegisters(UnitRegistersMatmulRoutineSettings),
    UnitWholeK(UnitWholeKMatmulRoutineSettings),
    PlaneShuffle(PlaneShuffleMatmulRoutineSettings),
    CubeShuffle(CubeShuffleMatmulRoutineSettings),
    CubeStaged(CubeStagedMatmulRoutineSettings),
    CubeStagedFiller(CubeStagedFillerMatmulRoutineSettings),
    CubeStagedTmaStored(CubeStagedTmaStoredMatmulRoutineSettings),
    CubeStagedWgmma(CubeStagedWgmmaMatmulRoutineSettings),
    CubeStagedRegisters(CubeStagedRegistersMatmulRoutineSettings),
    CubeStagedInteger(CubeStagedIntegerMatmulRoutineSettings),
    HypercubeLastArrival(HypercubeLastArrivalMatmulRoutineSettings),
    HypercubeShuffleLastArrival(HypercubeShuffleLastArrivalMatmulRoutineSettings),
}

impl MatmulRoutineSettings {
    /// Fallback settings tried in order when a tuned winner declines: the staged routine at its
    /// default, then the unit-registers floor that serves any float product on any device.
    pub const FALLBACK: [Self; 2] = [
        Self::CubeStaged(CubeStagedMatmulRoutineSettings::DEFAULT),
        Self::UnitRegisters(UnitRegistersMatmulRoutineSettings::DEFAULT),
    ];

    /// Returns the staged last-arrival settings when this configuration is
    /// [`HypercubeLastArrival`](Self::HypercubeLastArrival).
    pub const fn last_arrival(&self) -> Option<HypercubeLastArrivalMatmulRoutineSettings> {
        match self {
            Self::HypercubeLastArrival(settings) => Some(*settings),
            _ => None,
        }
    }

    /// Whether this configuration requires a [`MatmulWorkspace`](crate::kernels::MatmulWorkspace).
    pub const fn uses_workspace(&self) -> bool {
        matches!(
            self,
            Self::HypercubeLastArrival(_) | Self::HypercubeShuffleLastArrival(_)
        )
    }
}

impl core::fmt::Display for MatmulRoutineSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::UnitRegisters(settings) => settings.fmt(f),
            Self::UnitWholeK(settings) => settings.fmt(f),
            Self::PlaneShuffle(settings) => settings.fmt(f),
            Self::CubeShuffle(settings) => settings.fmt(f),
            Self::CubeStaged(settings) => settings.fmt(f),
            Self::CubeStagedFiller(settings) => settings.fmt(f),
            Self::CubeStagedTmaStored(settings) => settings.fmt(f),
            Self::CubeStagedWgmma(settings) => settings.fmt(f),
            Self::CubeStagedRegisters(settings) => settings.fmt(f),
            Self::CubeStagedInteger(settings) => settings.fmt(f),
            Self::HypercubeLastArrival(settings) => settings.fmt(f),
            Self::HypercubeShuffleLastArrival(settings) => settings.fmt(f),
        }
    }
}

impl From<UnitRegistersMatmulRoutineSettings> for MatmulRoutineSettings {
    fn from(settings: UnitRegistersMatmulRoutineSettings) -> Self {
        Self::UnitRegisters(settings)
    }
}

impl From<UnitWholeKMatmulRoutineSettings> for MatmulRoutineSettings {
    fn from(settings: UnitWholeKMatmulRoutineSettings) -> Self {
        Self::UnitWholeK(settings)
    }
}

impl From<PlaneShuffleMatmulRoutineSettings> for MatmulRoutineSettings {
    fn from(settings: PlaneShuffleMatmulRoutineSettings) -> Self {
        Self::PlaneShuffle(settings)
    }
}

impl From<CubeShuffleMatmulRoutineSettings> for MatmulRoutineSettings {
    fn from(settings: CubeShuffleMatmulRoutineSettings) -> Self {
        Self::CubeShuffle(settings)
    }
}

impl From<CubeStagedMatmulRoutineSettings> for MatmulRoutineSettings {
    fn from(settings: CubeStagedMatmulRoutineSettings) -> Self {
        Self::CubeStaged(settings)
    }
}

impl From<CubeStagedFillerMatmulRoutineSettings> for MatmulRoutineSettings {
    fn from(settings: CubeStagedFillerMatmulRoutineSettings) -> Self {
        Self::CubeStagedFiller(settings)
    }
}

impl From<CubeStagedTmaStoredMatmulRoutineSettings> for MatmulRoutineSettings {
    fn from(settings: CubeStagedTmaStoredMatmulRoutineSettings) -> Self {
        Self::CubeStagedTmaStored(settings)
    }
}

impl From<CubeStagedWgmmaMatmulRoutineSettings> for MatmulRoutineSettings {
    fn from(settings: CubeStagedWgmmaMatmulRoutineSettings) -> Self {
        Self::CubeStagedWgmma(settings)
    }
}

impl From<CubeStagedRegistersMatmulRoutineSettings> for MatmulRoutineSettings {
    fn from(settings: CubeStagedRegistersMatmulRoutineSettings) -> Self {
        Self::CubeStagedRegisters(settings)
    }
}

impl From<CubeStagedIntegerMatmulRoutineSettings> for MatmulRoutineSettings {
    fn from(settings: CubeStagedIntegerMatmulRoutineSettings) -> Self {
        Self::CubeStagedInteger(settings)
    }
}

impl From<HypercubeLastArrivalMatmulRoutineSettings> for MatmulRoutineSettings {
    fn from(settings: HypercubeLastArrivalMatmulRoutineSettings) -> Self {
        Self::HypercubeLastArrival(settings)
    }
}

impl From<HypercubeShuffleLastArrivalMatmulRoutineSettings> for MatmulRoutineSettings {
    fn from(settings: HypercubeShuffleLastArrivalMatmulRoutineSettings) -> Self {
        Self::HypercubeShuffleLastArrival(settings)
    }
}
