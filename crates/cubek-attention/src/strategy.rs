//! How an [`Attention`](crate::Attention) chooses its kernel ([`AttentionStrategy`],
//! [`AttentionKernel`]).

use crate::kernels::AttentionRoutineSettings;
use core::fmt::{Display, Formatter};
use serde::{Deserialize, Serialize};

/// One attention kernel, named for its schedule: what a
/// [`Specific`](crate::AttentionStrategy::Specific) pin speaks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AttentionKernel {
    /// Every unit owning rows of one head: it asks nothing of the hardware, so it runs everywhere.
    Unit,
    /// A cube a box of queries, its planes of fragments contracting the stages it fills.
    CubeStaged,
    /// A cube a box of queries, its units contracting the stages it fills in their registers: it
    /// asks for no matrix instruction and no plane operation.
    CubeStagedRegisters,
    /// A cube a box of queries, its planes of shuffles reading the keys where they lie.
    CubeShuffle,
    /// Several cubes a box of queries, the last to arrive merging their partials.
    HypercubeLastArrivalShuffle,
    /// Several cubes a box of queries leaving their partials for the split-keys merge after it.
    HypercubeShufflePartial,
    /// Several cubes a box of queries, their plane fragments merging on the last arrival.
    HypercubeLastArrivalFragment,
    /// Several cubes a box of queries, their plane fragments leaving partials for the split-keys
    /// merge after it.
    HypercubeFragmentPartial,
    /// Every box's keys on one line its cubes share in runs.
    HypercubeStreamFragment,
}

impl AttentionKernel {
    /// Every kernel, in declaration order.
    pub const ALL: [Self; 9] = [
        Self::Unit,
        Self::CubeStaged,
        Self::CubeStagedRegisters,
        Self::CubeShuffle,
        Self::HypercubeLastArrivalShuffle,
        Self::HypercubeShufflePartial,
        Self::HypercubeLastArrivalFragment,
        Self::HypercubeFragmentPartial,
        Self::HypercubeStreamFragment,
    ];

    /// The kernels that read a packed cache as it lies, decoding it as they read it.
    pub const PACKED_READERS: [Self; 4] = [
        Self::HypercubeLastArrivalShuffle,
        Self::HypercubeShufflePartial,
        Self::CubeStaged,
        Self::CubeStagedRegisters,
    ];

    /// What a rule that named this kernel runs where it declines: the next kernel of its scope,
    /// down to the unit schedule, after which nothing. The stream schedule is in no rule.
    ///
    /// # Guarantees
    ///
    /// Followed from any kernel a rule names, it reaches the unit schedule, every kernel once.
    pub fn instead_by_rule(self) -> Option<Self> {
        match self {
            Self::CubeStaged => Some(Self::CubeStagedRegisters),
            Self::CubeStagedRegisters => Some(Self::CubeShuffle),
            Self::HypercubeLastArrivalShuffle => Some(Self::HypercubeShufflePartial),
            Self::HypercubeLastArrivalFragment => Some(Self::HypercubeFragmentPartial),
            Self::CubeShuffle | Self::HypercubeShufflePartial | Self::HypercubeFragmentPartial => {
                Some(Self::Unit)
            }
            Self::Unit | Self::HypercubeStreamFragment => None,
        }
    }
}

impl Display for AttentionKernel {
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::Unit => "unit-attention",
            Self::CubeStaged => "cube-staged-attention",
            Self::CubeStagedRegisters => "cube-staged-registers-attention",
            Self::CubeShuffle => "cube-shuffle-attention",
            Self::HypercubeLastArrivalShuffle => "hypercube-last-arrival-shuffle-attention",
            Self::HypercubeShufflePartial => "hypercube-shuffle-partial-attention",
            Self::HypercubeLastArrivalFragment => "hypercube-last-arrival-fragment-attention",
            Self::HypercubeFragmentPartial => "hypercube-fragment-partial-attention",
            Self::HypercubeStreamFragment => "hypercube-stream-fragment-attention",
        })
    }
}

/// How an attention chooses its kernel: by rule, one kernel at its lead, or one kernel at one
/// setting.
///
/// # Guarantees
///
/// - [`Heuristic`](Self::Heuristic) runs the kernels its race names in rule order, each at its
///   lead, and falls back to the next only where one declines as unsupported. Over a float cache
///   the chain ends on the unit schedule. Over a packed cache it runs only the kernels that read
///   one, and returns the last decline where none serves.
/// - [`Specific`](Self::Specific) and [`Configured`](Self::Configured) run their kernel alone, with
///   no fallback, and decline a kernel that reads no packed cache over a packed cache.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum AttentionStrategy {
    #[default]
    Heuristic,
    Specific(AttentionKernel),
    Configured(AttentionRoutineSettings),
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Nothing follows the unit schedule, nor the stream schedule, which no rule names.
    #[test]
    fn nothing_follows_the_unit_or_the_stream_routine() {
        for kernel in [
            AttentionKernel::Unit,
            AttentionKernel::HypercubeStreamFragment,
        ] {
            assert_eq!(kernel.instead_by_rule(), None, "{kernel}");
        }
    }
}
