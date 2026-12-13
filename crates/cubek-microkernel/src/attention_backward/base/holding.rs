use super::AttentionBackwardWorkItem;
use crate::attention::plane::ScoreHolder;
use crate::matmul::plane::PlaneFragmentMatmulMicrokernel;
use cubecl::tile::Scratch;

/// Where a plane keeps a step's score, and what its gradients' sums bounce through as their scale
/// is taken.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ScoreHolding {
    pub holder: ScoreHolder,
    pub scratch: Scratch,
}

impl ScoreHolding {
    /// `holder`, and `scratch` for sums drained through `sum`'s instruction: as asked where the
    /// instruction drains by bouncing its cells through shared memory, a cmma one; none for one
    /// whose units hold their own cells and scale them in place, where one tile at a time is the
    /// least it bounces. `None` for a whole grid on such an instruction, which would bounce
    /// nothing either.
    pub fn new(
        holder: ScoreHolder,
        scratch: Scratch,
        sum: &PlaneFragmentMatmulMicrokernel,
    ) -> Option<Self> {
        let bounces = sum.cost().bounced_cell.is_some();
        let scratch = match (bounces, scratch) {
            (true, scratch) => Some(scratch),
            (false, Scratch::None | Scratch::OneTile) => Some(Scratch::None),
            (false, Scratch::WholeGrid) => None,
        };
        scratch.map(|scratch| Self { holder, scratch })
    }

    /// Bytes of a plane's windows over a step's score of `cells` cells: the scores and the
    /// gradient against the probabilities at the sum's element, and the one the next contraction
    /// loads at the stored one; none for a score held in fragments.
    pub fn window_bytes(&self, cells: usize, item: &AttentionBackwardWorkItem) -> usize {
        match self.holder {
            ScoreHolder::Window => cells * (2 * item.sum.size() + item.element.size()),
            ScoreHolder::Fragments => 0,
        }
    }
}

/// ` held` for a score held in fragments, and ` scratch=whole` for a whole grid bounced at once.
impl core::fmt::Display for ScoreHolding {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        if self.holder == ScoreHolder::Fragments {
            write!(f, " held")?;
        }
        match self.scratch {
            Scratch::WholeGrid => write!(f, " scratch=whole"),
            Scratch::OneTile | Scratch::None => Ok(()),
        }
    }
}

/// A plane's score and where it holds it, as its microkernel names itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ScoreFragments {
    pub score: PlaneFragmentMatmulMicrokernel,
    pub holding: ScoreHolding,
}

/// The score's instruction, its grid of fragments and where it holds the score.
impl core::fmt::Display for ScoreFragments {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let grid = self.score.grid();
        write!(
            f,
            "{} fragments={}x{}",
            self.score.instruction(),
            grid.along_m,
            grid.along_n
        )?;
        write!(f, "{}", self.holding)
    }
}
