use super::DualContractGradWorkItem;
use crate::dual_contract::plane::ScoreHolder;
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
    /// whose units hold their own cells and scale them in place.
    pub fn new(
        holder: ScoreHolder,
        scratch: Scratch,
        sum: &PlaneFragmentMatmulMicrokernel,
    ) -> Self {
        let scratch = match sum.cost().bounced_cell {
            Some(_) => scratch,
            None => Scratch::None,
        };
        Self { holder, scratch }
    }

    /// Itself where it bounces what `asked` asks of it. `None` where a whole grid was asked of
    /// sums that bounce nothing, which runs as one tile does.
    pub fn keeping(self, asked: Scratch) -> Option<Self> {
        match asked {
            Scratch::WholeGrid => (self.scratch == Scratch::WholeGrid).then_some(self),
            Scratch::None | Scratch::OneTile => Some(self),
        }
    }

    /// Bytes of a plane's windows over a step's score of `cells` cells: the scores and the
    /// gradient against the probabilities at the sum's element, and the one the next contraction
    /// loads at the stored one; none for a score held in fragments.
    pub fn window_bytes(&self, cells: usize, item: &DualContractGradWorkItem) -> usize {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dual_contract::Q;
    use crate::matmul::plane::{PlaneFragmentGrid, PlaneFragmentMatmulMicrokernelSettings};
    use cubecl::features::MmaConfig;
    use cubecl::ir::{ElemType, FloatKind};
    use cubek_std::{Hardware, devices};

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);

    /// An H100 offering the fragment API's `f16` `16 × 16 × 16` and the manual `16 × 8 × 16`, both
    /// summed in `f32`.
    fn nvidia() -> Hardware {
        let shape = |(m, n, k)| MmaConfig {
            a_type: F16,
            b_type: F16,
            cd_type: F32,
            m,
            n,
            k,
        };
        let hw = devices::offering_cmma(devices::bare_h100(), [shape((16, 16, 16))]);
        devices::offering_mma(hw, [shape((16, 8, 16))])
    }

    /// A head dim of 16, one call of the fragment API deep.
    fn item() -> DualContractGradWorkItem {
        DualContractGradWorkItem {
            element: F16,
            sum: F32,
            group: 1,
            head_dim: 16,
            val_dim: 16,
        }
    }

    /// The score's plane on NVIDIA held as `holder` says: through windows on the fragment API,
    /// which bounces its cells through shared memory as it drains; in fragments on the manual
    /// `mma`, whose units hold their own cells.
    fn score(holder: ScoreHolder) -> PlaneFragmentMatmulMicrokernel {
        let (hw, item) = (nvidia(), item().score(Q));
        let grid = PlaneFragmentMatmulMicrokernelSettings::DEFAULT;
        let [queries, keys] = PlaneFragmentGrid::from(grid)
            .unit_tile(&hw, &item)
            .expect("NVIDIA tiles the score");
        holder
            .sum_plane(&hw, &item, grid, [queries, keys, 16])
            .expect("NVIDIA runs the score's plane")
    }

    /// A sum that bounces its cells keeps the scratch asked, a whole grid included.
    #[test]
    fn a_bouncing_sum_keeps_the_scratch_asked() {
        let sum = score(ScoreHolder::Window);
        assert!(sum.cost().bounced_cell.is_some());
        for scratch in [Scratch::None, Scratch::OneTile, Scratch::WholeGrid] {
            let holding = ScoreHolding::new(ScoreHolder::Window, scratch, &sum).keeping(scratch);
            assert_eq!(holding.map(|holding| holding.scratch), Some(scratch));
        }
    }

    /// A sum whose units scale their own cells takes no scratch for one tile at a time, the least
    /// it would bounce.
    #[test]
    fn a_sum_bouncing_nothing_takes_no_scratch_for_one_tile() {
        let sum = score(ScoreHolder::Fragments);
        assert!(sum.cost().bounced_cell.is_none());
        let holding = ScoreHolding::new(ScoreHolder::Fragments, Scratch::OneTile, &sum)
            .keeping(Scratch::OneTile);
        assert_eq!(holding.map(|holding| holding.scratch), Some(Scratch::None));
    }

    /// A whole grid on a sum whose units scale their own cells resolves to none, and is not kept:
    /// it would bounce nothing either.
    #[test]
    fn a_whole_grid_on_a_sum_bouncing_nothing_is_not_kept() {
        let sum = score(ScoreHolder::Fragments);
        let holding = ScoreHolding::new(ScoreHolder::Fragments, Scratch::WholeGrid, &sum);
        assert_eq!(holding.scratch, Scratch::None);
        assert_eq!(holding.keeping(Scratch::WholeGrid), None);
    }

    /// Windows over a step hold the scores and the gradient against the probabilities at the
    /// sum's element, and the cast gradient at the stored one, a cell each.
    #[test]
    fn windows_hold_two_sums_and_a_cast_gradient_a_cell() {
        let holding = ScoreHolding {
            holder: ScoreHolder::Window,
            scratch: Scratch::OneTile,
        };
        // 32 × 32 cells of two f32 sums and an f16 cast.
        assert_eq!(
            holding.window_bytes(32 * 32, &item()),
            32 * 32 * (2 * 4 + 2)
        );
    }

    /// A score held in fragments holds no window.
    #[test]
    fn a_score_held_in_fragments_holds_no_window() {
        let holding = ScoreHolding {
            holder: ScoreHolder::Fragments,
            scratch: Scratch::None,
        };
        assert_eq!(holding.window_bytes(32 * 32, &item()), 0);
    }
}
