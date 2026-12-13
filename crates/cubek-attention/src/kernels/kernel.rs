//! The attention kernels a caller names ([`AttentionKernel`]).

use core::fmt::{Display, Formatter};
use serde::{Deserialize, Serialize};

/// One attention kernel, named for its routine: what a
/// [`Specific`](crate::AttentionStrategy::Specific) pin speaks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AttentionKernel {
    /// Every unit owning rows of one head: it asks nothing of the hardware, so it runs everywhere.
    Unit,
    /// A cube a box of queries, its planes of fragments contracting the stages it fills.
    CubeStaged,
    /// A cube a box of queries, its planes of shuffles reading the keys where they lie.
    CubeShuffle,
    /// Several cubes a box of queries, the last to arrive merging their partials.
    HypercubeLastArrivalShuffle,
    /// Several cubes a box of queries leaving their partials for the split-keys merge after it.
    HypercubeShufflePartial,
    /// Several cubes a box of queries, their plane fragments leaving partials for the split-keys
    /// merge after it.
    HypercubeFragmentPartial,
    /// Every box's keys on one line its cubes share in runs.
    HypercubeStreamFragment,
}

impl AttentionKernel {
    /// Every kernel, in declaration order.
    pub const ALL: [Self; 7] = [
        Self::Unit,
        Self::CubeStaged,
        Self::CubeShuffle,
        Self::HypercubeLastArrivalShuffle,
        Self::HypercubeShufflePartial,
        Self::HypercubeFragmentPartial,
        Self::HypercubeStreamFragment,
    ];

    /// The kernels that read a packed cache as it lies, decoding it as they read it.
    pub const PACKED_READERS: [Self; 3] = [
        Self::HypercubeLastArrivalShuffle,
        Self::HypercubeShufflePartial,
        Self::CubeStaged,
    ];

    /// What a rule that named this kernel runs where it declines: the next kernel of its scope,
    /// down to the unit routine, after which nothing. The stream routine is in no rule.
    pub fn instead_by_rule(self) -> Option<Self> {
        match self {
            Self::CubeStaged => Some(Self::CubeShuffle),
            Self::HypercubeLastArrivalShuffle => Some(Self::HypercubeShufflePartial),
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
            Self::CubeShuffle => "cube-shuffle-attention",
            Self::HypercubeLastArrivalShuffle => "hypercube-last-arrival-shuffle-attention",
            Self::HypercubeShufflePartial => "hypercube-shuffle-partial-attention",
            Self::HypercubeFragmentPartial => "hypercube-fragment-partial-attention",
            Self::HypercubeStreamFragment => "hypercube-stream-fragment-attention",
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every kernel a rule names reaches the unit routine, and nothing follows it.
    #[test]
    fn every_rule_ends_at_the_unit_routine() {
        let ruled = AttentionKernel::ALL
            .into_iter()
            .filter(|&kernel| kernel != AttentionKernel::HypercubeStreamFragment);
        for kernel in ruled {
            let last =
                core::iter::successors(Some(kernel), |kernel| kernel.instead_by_rule()).last();
            assert_eq!(last, Some(AttentionKernel::Unit), "{kernel}");
        }
    }
}
