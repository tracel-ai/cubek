//! The settings of any attention kernel ([`AttentionRoutineSettings`]).

use crate::kernels::{
    AttentionKernel, CubeShuffleAttentionRoutineSettings, CubeStagedAttentionRoutineSettings,
    HypercubeFragmentPartialAttentionRoutineSettings, HypercubeShuffleAttentionRoutineSettings,
    HypercubeStreamFragmentAttentionRoutineSettings, UnitAttentionRoutineSettings,
};
use core::fmt::{Display, Formatter};

/// One attention kernel at one of its settings: what a
/// [`Configured`](crate::AttentionStrategy::Configured) strategy runs, and what a candidate
/// launches.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AttentionRoutineSettings {
    Unit(UnitAttentionRoutineSettings),
    CubeStaged(CubeStagedAttentionRoutineSettings),
    CubeShuffle(CubeShuffleAttentionRoutineSettings),
    HypercubeLastArrivalShuffle(HypercubeShuffleAttentionRoutineSettings),
    HypercubeShufflePartial(HypercubeShuffleAttentionRoutineSettings),
    HypercubeFragmentPartial(HypercubeFragmentPartialAttentionRoutineSettings),
    HypercubeStreamFragment(HypercubeStreamFragmentAttentionRoutineSettings),
}

impl AttentionRoutineSettings {
    /// The kernel these settings launch.
    pub fn kernel(&self) -> AttentionKernel {
        match self {
            Self::Unit(_) => AttentionKernel::Unit,
            Self::CubeStaged(_) => AttentionKernel::CubeStaged,
            Self::CubeShuffle(_) => AttentionKernel::CubeShuffle,
            Self::HypercubeLastArrivalShuffle(_) => AttentionKernel::HypercubeLastArrivalShuffle,
            Self::HypercubeShufflePartial(_) => AttentionKernel::HypercubeShufflePartial,
            Self::HypercubeFragmentPartial(_) => AttentionKernel::HypercubeFragmentPartial,
            Self::HypercubeStreamFragment(_) => AttentionKernel::HypercubeStreamFragment,
        }
    }
}

/// The kernel's name, then its knobs.
impl Display for AttentionRoutineSettings {
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        let kernel = self.kernel();
        match self {
            Self::Unit(settings) => write!(f, "{kernel} {settings}"),
            Self::CubeStaged(settings) => write!(f, "{kernel} {settings}"),
            Self::CubeShuffle(settings) => write!(f, "{kernel} {settings}"),
            Self::HypercubeLastArrivalShuffle(settings)
            | Self::HypercubeShufflePartial(settings) => {
                write!(f, "{kernel} {settings}")
            }
            Self::HypercubeFragmentPartial(settings) => write!(f, "{kernel} {settings}"),
            Self::HypercubeStreamFragment(settings) => write!(f, "{kernel} {settings}"),
        }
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

impl From<CubeShuffleAttentionRoutineSettings> for AttentionRoutineSettings {
    fn from(settings: CubeShuffleAttentionRoutineSettings) -> Self {
        Self::CubeShuffle(settings)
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
