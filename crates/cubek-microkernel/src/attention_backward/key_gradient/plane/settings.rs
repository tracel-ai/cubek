use crate::attention::plane::ScoreHolder;
use crate::attention_backward::base::ScoreHolding;
use core::num::NonZeroUsize;
use cubecl::tile::Scratch;

/// The instructions a plane's tile holds along the keys and along a stage of queries, how much of
/// the keys' gradient its scale bounces through shared memory at once, and where it keeps the
/// score ([`ScoreHolder`]): in windows of shared memory, read through cmma, or in its own manual
/// `mma` fragments. The instruction is not a setting: it follows from where the score is held.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneKeyGradientMicrokernelSettings {
    pub seq_kv: NonZeroUsize,
    pub seq_q: NonZeroUsize,
    pub scratch: Scratch,
    pub score: ScoreHolder,
}

impl PlaneKeyGradientMicrokernelSettings {
    pub const DEFAULT: Self = Self::fragments(2, 2);

    /// The default, a fragment of each, more fragments along the keys or along the queries, and
    /// the whole grid of both gradients bounced at once; then the default and the wider grids
    /// with the score held in its fragments, and a fragment of keys against two and four of
    /// queries: a plane's gradients over a wide head dim held without spilling its registers.
    pub const LISTED: [Self; 10] = [
        Self::DEFAULT,
        Self::fragments(1, 1),
        Self::fragments(4, 2),
        Self::fragments(2, 4),
        Self::DEFAULT.whole_grid(),
        Self::DEFAULT.score_in_fragments(),
        Self::fragments(4, 2).score_in_fragments(),
        Self::fragments(2, 4).score_in_fragments(),
        Self::fragments(1, 2).score_in_fragments(),
        Self::fragments(1, 4).score_in_fragments(),
    ];

    /// `keys` units of keys against `queries` units of queries, the score read through windows,
    /// one fragment bounced at a time where its instruction bounces any.
    ///
    /// # Panics
    ///
    /// On a count of zero.
    pub const fn fragments(keys: usize, queries: usize) -> Self {
        Self {
            seq_kv: NonZeroUsize::new(keys).unwrap(),
            seq_q: NonZeroUsize::new(queries).unwrap(),
            scratch: Scratch::OneTile,
            score: ScoreHolder::Window,
        }
    }

    /// These settings on the manual `mma`, the score kept in its fragments.
    pub const fn score_in_fragments(self) -> Self {
        Self {
            score: ScoreHolder::Fragments,
            ..self
        }
    }

    /// These settings bouncing the sums' whole grids at once.
    pub const fn whole_grid(self) -> Self {
        Self {
            scratch: Scratch::WholeGrid,
            ..self
        }
    }
}

impl core::fmt::Display for PlaneKeyGradientMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let holding = ScoreHolding {
            holder: self.score,
            scratch: self.scratch,
        };
        write!(f, "fragments={}x{}{holding}", self.seq_kv, self.seq_q)
    }
}
