use crate::attention::plane::ScoreHolder;
use crate::attention_backward::base::ScoreHolding;
use core::num::NonZeroUsize;
use cubecl::tile::Scratch;

/// The shape of the tile a plane holds along the queries and along a stage of keys, in units of the
/// device's matrix unit for the operands ([`PlaneFragmentGrid::unit_tile`](crate::matmul::plane::PlaneFragmentGrid::unit_tile)), how much of the
/// query's gradient its scale bounces through shared memory at once, and where it keeps the score
/// ([`ScoreHolder`]): in windows of shared memory, read through cmma, or in its own manual `mma`
/// fragments. The instruction is not a setting: it follows from where the score is held.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneQueryGradientMicrokernelSettings {
    pub seq_q: NonZeroUsize,
    pub seq_kv: NonZeroUsize,
    pub scratch: Scratch,
    pub score: ScoreHolder,
}

impl PlaneQueryGradientMicrokernelSettings {
    pub const DEFAULT: Self = Self::fragments(2, 2);

    /// The default, a fragment of each, more fragments along the queries or along the keys, and
    /// the whole grid of the query gradient bounced at once; then the default, the wider grids and
    /// a fragment of queries against four and two of keys, the score held in its fragments.
    pub const LISTED: [Self; 10] = [
        Self::DEFAULT,
        Self::fragments(1, 1),
        Self::fragments(4, 2),
        Self::fragments(2, 4),
        Self::DEFAULT.whole_grid(),
        Self::DEFAULT.score_in_fragments(),
        Self::fragments(4, 2).score_in_fragments(),
        Self::fragments(2, 4).score_in_fragments(),
        Self::NARROW_HELD,
        Self::fragments(1, 2).score_in_fragments(),
    ];

    /// A fragment of queries against four of keys, the score held in its fragments: a narrow
    /// plane, whose stage of keys more planes of a cube share.
    pub const NARROW_HELD: Self = Self::fragments(1, 4).score_in_fragments();

    /// `queries` units of queries against `keys` units of keys, the score read through windows,
    /// one fragment bounced at a time where its instruction bounces any.
    ///
    /// # Panics
    ///
    /// On a count of zero.
    pub const fn fragments(queries: usize, keys: usize) -> Self {
        Self {
            seq_q: NonZeroUsize::new(queries).unwrap(),
            seq_kv: NonZeroUsize::new(keys).unwrap(),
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

    /// These settings bouncing the sum's whole grid at once.
    pub const fn whole_grid(self) -> Self {
        Self {
            scratch: Scratch::WholeGrid,
            ..self
        }
    }
}

impl core::fmt::Display for PlaneQueryGradientMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let holding = ScoreHolding {
            holder: self.score,
            scratch: self.scratch,
        };
        write!(f, "fragments={}x{}{holding}", self.seq_q, self.seq_kv)
    }
}
