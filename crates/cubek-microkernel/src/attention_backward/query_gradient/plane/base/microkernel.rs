use super::PlaneQueryGradientMicrokernel;
use crate::attention::{G, Q, S};
use crate::attention_backward::base::{
    ScoreWindows, drain_scaled, held_probabilities, held_score_gradient, window_probabilities,
    window_score_gradient,
};
use crate::matmul::MatmulOperands;
use cubecl::tile::stage::{FragmentLoads, Pipelining};
use cubecl::tile::{Level, Region, Scratch, Semiring, Space, StageStorage, Stages, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// [`PlaneQueryGradientMicrokernel::query_gradient`].
#[cube]
#[allow(clippy::too_many_arguments)]
pub fn plane_query_gradient<EA: Float, ES: Float>(
    queries: &Region,
    query_gradient: &Tile,
    delta: &Tile,
    query: &Tile,
    key: &Tile,
    value: &Tile,
    out: &Tile,
    out_gradient: &Tile,
    logsumexp: &Tile,
    bias: &Tile,
    steps: usize,
    scale: EA,
    #[comptime] microkernel: PlaneQueryGradientMicrokernel,
    #[comptime] pipelining: Pipelining,
    #[comptime] planes: usize,
) {
    // A tile's clone is a handle to the same cells: the dot product lands in `delta`.
    let mut delta = delta.clone();
    delta.dot::<EA>(out_gradient, out);

    let walk = queries.walk().range(0, steps);

    // The query and the output's gradient span no key: staged once, before the walk.
    let mut staged_query = query.stage_for(&walk, StageStorage::STRIDED, None);
    staged_query.copy_from(query);
    let mut staged_out_gradient = out_gradient.stage_for(&walk, StageStorage::STRIDED, None);
    staged_out_gradient.copy_from(out_gradient);

    let windows = ScoreWindows::held_or_open::<EA, ES>(
        &walk,
        comptime!(vec![G, Q, S]),
        microkernel.holding.holder,
    );
    let gradient = ScoreWindows::cast_box::<EA>(
        &windows,
        &walk,
        comptime!(vec![G, Q, S]),
        &staged_out_gradient,
    );
    let sum = open_sum::<EA>(query_gradient, &gradient, key, microkernel.holding.scratch);

    // The query, the output's gradient and the dot products land before any is read.
    sync_plane();

    let mut stages = Stages::smem(&walk, key, value, StageStorage::STRIDED, pipelining, None);

    stages.walk(walk, |slot, stage| {
        let bias = bias.at(stage);
        slot.consume(|key, value| {
            step::<EA, ES>(
                stage,
                &sum,
                &windows,
                &staged_query,
                &staged_out_gradient,
                key,
                value,
                &bias,
                logsumexp,
                &delta,
                scale,
                microkernel,
                microkernel.score_levels(&[(Q, planes)]),
                microkernel.score_gradient_levels(&[(Q, planes)]),
                pipelining.fragments,
            );
        });
    });

    drain_scaled::<EA>(&sum, query_gradient, scale, microkernel.seq_q());
}

/// [`PlaneQueryGradientMicrokernel::open_sum`], its scale bouncing through `scratch`.
#[cube]
pub fn open_sum<EA: Float>(
    query_gradient: &Tile,
    gradient: &Tile,
    key: &Tile,
    #[comptime] scratch: Scratch,
) -> Tile {
    let mut sum = query_gradient
        .accumulator::<EA>(gradient, key, Semiring::SumProd)
        .with_scratch(scratch);
    sum.zero();
    sum
}

/// [`PlaneQueryGradientMicrokernel::step`], through the windows where there are any, held in the
/// fragments where there are none.
#[cube]
#[allow(clippy::too_many_arguments)]
pub fn step<EA: Float, ES: Float>(
    stage: &Region,
    sum: &Tile,
    windows: &ComptimeOption<ScoreWindows>,
    query: &Tile,
    out_gradient: &Tile,
    key: &Tile,
    value: &Tile,
    bias: &Tile,
    logsumexp: &Tile,
    delta: &Tile,
    scale: EA,
    #[comptime] microkernel: PlaneQueryGradientMicrokernel,
    #[comptime] score_levels: Vec<Level>,
    #[comptime] score_gradient_levels: Vec<Level>,
    #[comptime] fragments: FragmentLoads,
) {
    #[comptime]
    match windows {
        ComptimeOption::Some(windows) => window_step::<EA>(
            stage,
            sum,
            windows,
            query,
            out_gradient,
            key,
            value,
            bias,
            logsumexp,
            delta,
            scale,
            microkernel,
            score_levels,
            score_gradient_levels,
            fragments,
        ),
        ComptimeOption::None => held_step::<EA, ES>(
            stage,
            sum,
            query,
            out_gradient,
            key,
            value,
            bias,
            logsumexp,
            delta,
            scale,
            microkernel,
            score_levels,
            score_gradient_levels,
            fragments,
        ),
    }
}

/// [`step`] with the score and the gradient against its probabilities in the plane's windows,
/// met on `sync_plane` around each.
#[cube]
#[allow(clippy::too_many_arguments)]
fn window_step<EA: Float>(
    stage: &Region,
    sum: &Tile,
    windows: &ScoreWindows,
    query: &Tile,
    out_gradient: &Tile,
    key: &Tile,
    value: &Tile,
    bias: &Tile,
    logsumexp: &Tile,
    delta: &Tile,
    scale: EA,
    #[comptime] microkernel: PlaneQueryGradientMicrokernel,
    #[comptime] score_levels: Vec<Level>,
    #[comptime] score_gradient_levels: Vec<Level>,
    #[comptime] fragments: FragmentLoads,
) {
    window_probabilities::<EA>(
        &windows.scores,
        query,
        key,
        bias,
        logsumexp,
        scale,
        S,
        score_levels,
        fragments,
    );
    window_score_gradient::<EA>(
        &windows.scores,
        &windows.gradients,
        &windows.cast,
        out_gradient,
        value,
        delta,
        S,
        score_gradient_levels,
        fragments,
    );

    // A tile's clone is a handle to the same cells: the shared microkernel reads the gradient
    // and adds into the sum through it.
    microkernel.query_gradient.runtime().matmul(
        stage,
        &sum.clone(),
        &windows.cast,
        key,
        None,
        MatmulOperands::AS_BOUND,
        fragments,
    );
}

/// [`step`] with the score and the gradient against its probabilities held in their own
/// fragments, the registers of the units that hold them, queries first: the probabilities and the
/// gradient against the score taken in place, each row reading its query's logsumexp and dot
/// product, and the gradient cast in its registers as the `A` of the query's gradient, read in
/// runs of its cells along the stage's keys. Nothing passes through shared memory, so the plane
/// meets on nothing.
#[cube]
#[allow(clippy::too_many_arguments)]
fn held_step<EA: Float, ES: Float>(
    stage: &Region,
    sum: &Tile,
    query: &Tile,
    out_gradient: &Tile,
    key: &Tile,
    value: &Tile,
    bias: &Tile,
    logsumexp: &Tile,
    delta: &Tile,
    scale: EA,
    #[comptime] microkernel: PlaneQueryGradientMicrokernel,
    #[comptime] score_levels: Vec<Level>,
    #[comptime] score_gradient_levels: Vec<Level>,
    #[comptime] fragments: FragmentLoads,
) {
    let space = comptime!(Space::new(&[
        (G, 1),
        (Q, microkernel.seq_q()),
        (S, microkernel.seq_kv())
    ]));

    let scores = held_probabilities::<EA>(
        query,
        key,
        bias,
        logsumexp,
        scale,
        S,
        space.clone(),
        score_levels,
        fragments,
    );
    let gradients = held_score_gradient::<EA>(
        &scores,
        out_gradient,
        value,
        delta,
        S,
        space,
        score_gradient_levels,
        fragments,
    );

    microkernel.query_gradient.runtime().matmul(
        stage,
        sum,
        &gradients.cast::<ES>(),
        key,
        None,
        MatmulOperands::AS_BOUND,
        fragments,
    );
}
