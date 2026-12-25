//! The settings of any attention kernel ([`AttentionRoutineSettings`]).

use crate::kernels::{
    AttentionKernel, CubeShuffleAttentionRoutineSettings, CubeStagedAttentionRoutineSettings,
    CubeStagedIntegerAttentionRoutineSettings, CubeStagedRegistersAttentionRoutineSettings,
    HypercubeFragmentPartialAttentionRoutineSettings,
    HypercubeLastArrivalFragmentAttentionRoutineSettings,
    HypercubeLastArrivalShuffleAttentionRoutineSettings,
    HypercubeShufflePartialAttentionRoutineSettings,
    HypercubeStreamFragmentAttentionRoutineSettings, UnitAttentionRoutineSettings,
};
use core::fmt::{Display, Formatter};

/// One attention kernel at one of its settings: what a
/// [`Configured`](crate::AttentionStrategy::Configured) strategy runs, and what a candidate
/// launches.
///
/// # Guarantees
///
/// [`kernel`](Self::kernel) is the kernel whose routine lists the settings each variant holds, and
/// the settings display as that kernel's name, then their knobs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AttentionRoutineSettings {
    Unit(UnitAttentionRoutineSettings),
    CubeStaged(CubeStagedAttentionRoutineSettings),
    CubeStagedInteger(CubeStagedIntegerAttentionRoutineSettings),
    CubeStagedRegisters(CubeStagedRegistersAttentionRoutineSettings),
    CubeShuffle(CubeShuffleAttentionRoutineSettings),
    HypercubeLastArrivalShuffle(HypercubeLastArrivalShuffleAttentionRoutineSettings),
    HypercubeShufflePartial(HypercubeShufflePartialAttentionRoutineSettings),
    HypercubeLastArrivalFragment(HypercubeLastArrivalFragmentAttentionRoutineSettings),
    HypercubeFragmentPartial(HypercubeFragmentPartialAttentionRoutineSettings),
    HypercubeStreamFragment(HypercubeStreamFragmentAttentionRoutineSettings),
}

impl AttentionRoutineSettings {
    /// The kernel these settings launch.
    pub fn kernel(&self) -> AttentionKernel {
        match self {
            Self::Unit(_) => AttentionKernel::Unit,
            Self::CubeStaged(_) => AttentionKernel::CubeStaged,
            Self::CubeStagedInteger(_) => AttentionKernel::CubeStagedInteger,
            Self::CubeStagedRegisters(_) => AttentionKernel::CubeStagedRegisters,
            Self::CubeShuffle(_) => AttentionKernel::CubeShuffle,
            Self::HypercubeLastArrivalShuffle(_) => AttentionKernel::HypercubeLastArrivalShuffle,
            Self::HypercubeShufflePartial(_) => AttentionKernel::HypercubeShufflePartial,
            Self::HypercubeLastArrivalFragment(_) => AttentionKernel::HypercubeLastArrivalFragment,
            Self::HypercubeFragmentPartial(_) => AttentionKernel::HypercubeFragmentPartial,
            Self::HypercubeStreamFragment(_) => AttentionKernel::HypercubeStreamFragment,
        }
    }
}

/// The kernel's name, then its knobs.
impl Display for AttentionRoutineSettings {
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        let knobs: &dyn Display = match self {
            Self::Unit(settings) => settings,
            Self::CubeStaged(settings) => settings,
            Self::CubeStagedInteger(settings) => settings,
            Self::CubeStagedRegisters(settings) => settings,
            Self::CubeShuffle(settings) => settings,
            Self::HypercubeLastArrivalShuffle(settings)
            | Self::HypercubeShufflePartial(settings) => settings,
            Self::HypercubeLastArrivalFragment(settings) => settings,
            Self::HypercubeFragmentPartial(settings) => settings,
            Self::HypercubeStreamFragment(settings) => settings,
        };
        write!(f, "{} {knobs}", self.kernel())
    }
}

impl From<UnitAttentionRoutineSettings> for AttentionRoutineSettings {
    fn from(settings: UnitAttentionRoutineSettings) -> Self {
        Self::Unit(settings)
    }
}

impl From<CubeStagedAttentionRoutineSettings> for AttentionRoutineSettings {
    fn from(settings: CubeStagedAttentionRoutineSettings) -> Self {
        Self::CubeStaged(settings)
    }
}

impl From<CubeStagedIntegerAttentionRoutineSettings> for AttentionRoutineSettings {
    fn from(settings: CubeStagedIntegerAttentionRoutineSettings) -> Self {
        Self::CubeStagedInteger(settings)
    }
}

impl From<CubeStagedRegistersAttentionRoutineSettings> for AttentionRoutineSettings {
    fn from(settings: CubeStagedRegistersAttentionRoutineSettings) -> Self {
        Self::CubeStagedRegisters(settings)
    }
}

impl From<CubeShuffleAttentionRoutineSettings> for AttentionRoutineSettings {
    fn from(settings: CubeShuffleAttentionRoutineSettings) -> Self {
        Self::CubeShuffle(settings)
    }
}

impl From<HypercubeLastArrivalFragmentAttentionRoutineSettings> for AttentionRoutineSettings {
    fn from(settings: HypercubeLastArrivalFragmentAttentionRoutineSettings) -> Self {
        Self::HypercubeLastArrivalFragment(settings)
    }
}

impl From<HypercubeFragmentPartialAttentionRoutineSettings> for AttentionRoutineSettings {
    fn from(settings: HypercubeFragmentPartialAttentionRoutineSettings) -> Self {
        Self::HypercubeFragmentPartial(settings)
    }
}

impl From<HypercubeStreamFragmentAttentionRoutineSettings> for AttentionRoutineSettings {
    fn from(settings: HypercubeStreamFragmentAttentionRoutineSettings) -> Self {
        Self::HypercubeStreamFragment(settings)
    }
}
