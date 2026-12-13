//! What a step of both walks computes before its gradients' products, on a plane's tile: the
//! score and the probabilities read back from it, then the gradient against the score. Rows lie
//! along `Q` for a walk owned by queries, along `S` for one owned by keys; `along` is the other.

use cubecl::tile::stage::FragmentLoads;
use cubecl::tile::{Dimension, Level, Semiring, Space, Tile, Walk};
use cubecl::{self as cubecl, cube, prelude::*};

/// `window = lhs · rhs`, summed in `EA` on the plane's tile placed as `levels` state it below
/// the walker's planes, then drained into the plane's `window` of shared memory: where a plane
/// keeps a score, or the gradient against its probabilities, between two contractions. The tile
/// cuts the plane's tile into the calls of the instruction it picks and walks the contraction.
/// The caller meets the plane before the window is read.
#[cube]
fn contract_into<EA: Float>(
    window: &Tile,
    lhs: &Tile,
    rhs: &Tile,
    #[comptime] levels: Vec<Level>,
    #[comptime] fragments: FragmentLoads,
) {
    // The window, the accumulator and both operands on one grid below the planes' level: the
    // tile's walk of the contraction steps all three at that depth.
    let placed = window.with_levels(1usize, levels.clone());
    let lhs = lhs.with_levels(1usize, levels.clone());
    let rhs = rhs.with_levels(1usize, levels);
    let mut sum = placed.accumulator::<EA>(&lhs, &rhs, Semiring::SumProd);
    sum.zero();
    sum.mma_loading(&lhs, &rhs, fragments);
    sum.drained_into(&placed);
}

/// `lhs · rhs` summed in `EA` on the plane's tile, placed as `levels` state it below the walker's
/// planes, over `space`, and left in the fragments' registers: where a plane keeps a score, or the
/// gradient against its probabilities, when the next contraction reads it cast in place
/// ([`ScoreHolder::Fragments`](crate::attention::plane::ScoreHolder)). The tile cuts the sum into
/// cells the next contraction reads in runs.
#[cube]
pub fn contract_held<EA: Float>(
    lhs: &Tile,
    rhs: &Tile,
    #[comptime] space: Space,
    #[comptime] levels: Vec<Level>,
    #[comptime] fragments: FragmentLoads,
) -> Tile {
    let lhs = lhs.with_levels(1usize, levels.clone());
    let rhs = rhs.with_levels(1usize, levels.clone());
    let mut sum = Tile::placed_accumulator::<EA>(space, 1usize, levels, &lhs);
    sum.mma_loading(&lhs, &rhs, fragments);
    sum
}

/// The step's scores, `lhs · rhs`, contracted on `levels` into the plane's `scores` window, and
/// the probabilities read back there from each row's `logsumexp` at `scale`, the masking read
/// from `bias`. The plane meets once, between the two.
#[cube]
#[allow(clippy::too_many_arguments)]
pub fn window_probabilities<EA: Float>(
    scores: &Tile,
    lhs: &Tile,
    rhs: &Tile,
    bias: &Tile,
    logsumexp: &Tile,
    scale: EA,
    #[comptime] along: Dimension,
    #[comptime] levels: Vec<Level>,
    #[comptime] fragments: FragmentLoads,
) {
    contract_into::<EA>(scores, lhs, rhs, levels, fragments);

    // The scores' cells were stored in the fragments' layout; the softmax reads them by rows.
    sync_plane();

    scores
        .along(along)
        .probabilities::<EA>(scale, bias, logsumexp);
}

/// The gradient against the step's probabilities, `lhs · rhs`, contracted on `levels` into the
/// plane's `gradients` window, the gradient against the scores taken there from the probabilities
/// in `scores` and each row's `delta`, and that gradient cast into `cast` for the fragments to
/// load. The plane meets after each, so the cast lands before it is read and the probabilities are
/// read before their window is written again.
#[cube]
#[allow(clippy::too_many_arguments)]
pub fn window_score_gradient<EA: Float>(
    scores: &Tile,
    gradients: &Tile,
    cast: &Tile,
    lhs: &Tile,
    rhs: &Tile,
    delta: &Tile,
    #[comptime] along: Dimension,
    #[comptime] levels: Vec<Level>,
    #[comptime] fragments: FragmentLoads,
) {
    contract_into::<EA>(gradients, lhs, rhs, levels, fragments);

    sync_plane();

    gradients
        .along(along)
        .softmax_gradient::<EA>(&scores.along(along), delta);

    sync_plane();

    // A tile's clone is a handle to the same cells: the cast lands in `cast`.
    let mut cast = cast.clone();
    cast.copy_cast_from(gradients);

    sync_plane();
}

/// The step's scores, `lhs · rhs`, contracted on `levels` over `space` and held in the plane's
/// fragments, and the probabilities taken in place from each row's `logsumexp` at `scale`, the
/// masking read from `bias`. Nothing passes through shared memory.
#[cube]
#[allow(clippy::too_many_arguments)]
pub fn held_probabilities<EA: Float>(
    lhs: &Tile,
    rhs: &Tile,
    bias: &Tile,
    logsumexp: &Tile,
    scale: EA,
    #[comptime] along: Dimension,
    #[comptime] space: Space,
    #[comptime] levels: Vec<Level>,
    #[comptime] fragments: FragmentLoads,
) -> Tile {
    let scores = contract_held::<EA>(lhs, rhs, space, levels, fragments);
    scores
        .along(along)
        .probabilities::<EA>(scale, bias, logsumexp);
    scores
}

/// The gradient against the step's probabilities, `lhs · rhs`, contracted on `levels` over
/// `space` and held in the plane's fragments, and the gradient against the scores taken in place
/// from the held probabilities `scores` and each row's `delta`.
#[cube]
#[allow(clippy::too_many_arguments)]
pub fn held_score_gradient<EA: Float>(
    scores: &Tile,
    lhs: &Tile,
    rhs: &Tile,
    delta: &Tile,
    #[comptime] along: Dimension,
    #[comptime] space: Space,
    #[comptime] levels: Vec<Level>,
    #[comptime] fragments: FragmentLoads,
) -> Tile {
    let gradients = contract_held::<EA>(lhs, rhs, space, levels, fragments);
    gradients
        .along(along)
        .softmax_gradient::<EA>(&scores.along(along), delta);
    gradients
}

/// `queries`' steps from `first_step` to its last: a range takes its count of steps, so the steps
/// before the first are not walked past the end. A walk owned by keys past every query takes
/// none.
#[cube]
pub fn walk_from(queries: Walk, first_step: usize) -> Walk {
    let first = first_step.min(queries.total());
    let steps = queries.total() - first;
    queries.range(first, steps)
}
