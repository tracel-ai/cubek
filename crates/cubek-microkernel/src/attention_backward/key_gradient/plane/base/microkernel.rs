use super::PlaneKeyGradientMicrokernel;
use crate::attention::{D, DV, Q, S, StepRange};
use crate::attention_backward::base::{
    ScoreWindows, drain_scaled, held_probabilities, held_score_gradient, window_probabilities,
    window_score_gradient,
};
use crate::attention_backward::key_gradient::sums::KeyGradientSums;
use crate::matmul::MatmulOperands;
use cubecl::tile::stage::{FragmentLoads, Pipelining};
use cubecl::tile::{Level, Region, Space, StageStorage, Stages, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// [`PlaneKeyGradientMicrokernel::key_gradient`].
#[cube]
pub fn plane_key_gradient<EA: Float, ES: Float>(
    keys: &Region,
    key_gradient: &Tile,
    value_gradient: &Tile,
    query: &Tile,
    key: &Tile,
    value: &Tile,
    out_gradient: &Tile,
    logsumexp: &Tile,
    delta: &Tile,
    bias: &Tile,
    steps: StepRange,
    scale: EA,
    #[comptime] microkernel: PlaneKeyGradientMicrokernel,
    #[comptime] pipelining: Pipelining,
    #[comptime] planes: usize,
) {
    let heads = keys.walk();

    // Every head has the first's shape: the stages and windows are placed once, by its walk.
    let first_head = heads.region(0usize);
    let shape = first_head.walk();

    // The windows span the keys and one head's queries, the dimensions of every product out of
    // them; a score held in fragments needs none.
    let windows = ScoreWindows::held_or_open::<EA, ES>(
        &shape,
        comptime!(vec![S, Q]),
        microkernel.holding.holder,
    );

    let sums = KeyGradientSums::open::<EA>(
        key_gradient,
        value_gradient,
        &ScoreWindows::cast_box::<EA>(&windows, &shape, comptime!(vec![S, Q]), key),
        &query.at(&first_head),
        &out_gradient.at(&first_head),
        microkernel.holding.scratch,
    );

    // The keys and the values span no query: staged once, before the walk.
    let mut staged_key = key.stage_for(&shape, StageStorage::STRIDED, None);
    staged_key.copy_from(key);
    let mut staged_value = value.stage_for(&shape, StageStorage::STRIDED, None);
    staged_value.copy_from(value);

    sync_plane();

    // A runtime loop over the heads: one ring of stages, filled from each head's queries in turn.
    for g in 0..heads.total() {
        let head = heads.region(g);
        let queries = head.walk();

        let mut stages = Stages::smem(
            &queries,
            &query.at(&head),
            &out_gradient.at(&head),
            StageStorage::STRIDED,
            pipelining,
            None,
        );

        stages.walk(
            queries.range(steps.first_step, steps.step_count),
            |slot, stage| {
                let (bias, logsumexp, delta) =
                    (bias.at(stage), logsumexp.at(stage), delta.at(stage));
                slot.consume(|query, out_gradient| {
                    step::<EA, ES>(
                        stage,
                        &sums,
                        &windows,
                        &ComptimeOption::new_None(),
                        &staged_key,
                        &staged_value,
                        query,
                        out_gradient,
                        &bias,
                        &logsumexp,
                        &delta,
                        scale,
                        microkernel,
                        microkernel.score_levels(&[(S, planes)]),
                        microkernel.score_gradient_levels(&[(S, planes)]),
                        pipelining.fragments,
                    );
                });
            },
        );
    }

    store::<EA>(
        &sums.key,
        &sums.value,
        key_gradient,
        value_gradient,
        scale,
        microkernel.seq_kv(),
    );
}

/// [`PlaneKeyGradientMicrokernel::store`]: the keys' sum `key_sum` scaled, its `keys` rows,
/// drained into `key_gradient`, and the values' sum `value_sum` into `value_gradient`, all
/// windowed to one plane's keys.
#[cube]
pub fn store<EA: Float>(
    key_sum: &Tile,
    value_sum: &Tile,
    key_gradient: &Tile,
    value_gradient: &Tile,
    scale: EA,
    #[comptime] keys: usize,
) {
    drain_scaled::<EA>(key_sum, key_gradient, scale, keys);
    value_sum.drained_into(value_gradient);
}

/// [`PlaneKeyGradientMicrokernel::step`], through the windows where there are any, held in the
/// fragments where there are none.
#[cube]
pub fn step<EA: Float, ES: Float>(
    stage: &Region,
    sums: &KeyGradientSums,
    windows: &ComptimeOption<ScoreWindows>,
    left: &ComptimeOption<Tile>,
    key: &Tile,
    value: &Tile,
    query: &Tile,
    out_gradient: &Tile,
    bias: &Tile,
    logsumexp: &Tile,
    delta: &Tile,
    scale: EA,
    #[comptime] microkernel: PlaneKeyGradientMicrokernel,
    #[comptime] score_levels: Vec<Level>,
    #[comptime] score_gradient_levels: Vec<Level>,
    #[comptime] fragments: FragmentLoads,
) {
    #[comptime]
    match windows {
        ComptimeOption::Some(windows) => window_step::<EA>(
            stage,
            sums,
            windows,
            key,
            value,
            query,
            out_gradient,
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
            sums,
            left,
            key,
            value,
            query,
            out_gradient,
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
fn window_step<EA: Float>(
    stage: &Region,
    sums: &KeyGradientSums,
    windows: &ScoreWindows,
    key: &Tile,
    value: &Tile,
    query: &Tile,
    out_gradient: &Tile,
    bias: &Tile,
    logsumexp: &Tile,
    delta: &Tile,
    scale: EA,
    #[comptime] microkernel: PlaneKeyGradientMicrokernel,
    #[comptime] score_levels: Vec<Level>,
    #[comptime] score_gradient_levels: Vec<Level>,
    #[comptime] fragments: FragmentLoads,
) {
    let scores = &windows.scores;
    let mut cast = windows.cast.clone();

    window_probabilities::<EA>(
        scores,
        key,
        query,
        bias,
        logsumexp,
        scale,
        Q,
        score_levels,
        fragments,
    );

    sync_plane();

    cast.copy_cast_from(scores);

    // The probabilities land before the fragments load them.
    sync_plane();

    // A tile's clone is a handle to the same cells: the shared microkernel reads the
    // probabilities and adds into the sum through it.
    microkernel.value_gradient.runtime().matmul(
        stage,
        &sums.value.clone(),
        &cast.clone(),
        out_gradient,
        comptime!(Some(D)),
        MatmulOperands::AS_BOUND,
        fragments,
    );

    // The cast probabilities are read before the cast window is written again.
    window_score_gradient::<EA>(
        scores,
        &windows.gradients,
        &windows.cast,
        value,
        out_gradient,
        delta,
        Q,
        score_gradient_levels,
        fragments,
    );

    microkernel.key_gradient.runtime().matmul(
        stage,
        &sums.key.clone(),
        &cast.clone(),
        query,
        comptime!(Some(DV)),
        MatmulOperands::AS_BOUND,
        fragments,
    );
}

/// [`step`] with the score and the gradient against its probabilities held in their own
/// fragments, the registers of the units that hold them: the probabilities and the gradient
/// against the score taken in place, each cast in its registers as the `A` of the gradient that
/// contracts it, read in runs of its cells along the stage's queries. Nothing passes through
/// shared memory, so the plane meets on nothing, unless a share of the query's gradient asks for
/// the score's gradient `left` cast in a window.
#[cube]
fn held_step<EA: Float, ES: Float>(
    stage: &Region,
    sums: &KeyGradientSums,
    left: &ComptimeOption<Tile>,
    key: &Tile,
    value: &Tile,
    query: &Tile,
    out_gradient: &Tile,
    bias: &Tile,
    logsumexp: &Tile,
    delta: &Tile,
    scale: EA,
    #[comptime] microkernel: PlaneKeyGradientMicrokernel,
    #[comptime] score_levels: Vec<Level>,
    #[comptime] score_gradient_levels: Vec<Level>,
    #[comptime] fragments: FragmentLoads,
) {
    let space = comptime!(Space::new(&[
        (S, microkernel.seq_kv()),
        (Q, microkernel.seq_q())
    ]));

    let scores = held_probabilities::<EA>(
        key,
        query,
        bias,
        logsumexp,
        scale,
        Q,
        space.clone(),
        score_levels,
        fragments,
    );

    microkernel.value_gradient.runtime().matmul(
        stage,
        &sums.value,
        &scores.cast::<ES>(),
        out_gradient,
        comptime!(Some(D)),
        MatmulOperands::AS_BOUND,
        fragments,
    );

    let gradients = held_score_gradient::<EA>(
        &scores,
        value,
        out_gradient,
        delta,
        Q,
        space,
        score_gradient_levels.clone(),
        fragments,
    );

    microkernel.key_gradient.runtime().matmul(
        stage,
        &sums.key,
        &gradients.cast::<ES>(),
        query,
        comptime!(Some(DV)),
        MatmulOperands::AS_BOUND,
        fragments,
    );

    // A share of the query's gradient reads the score's gradient transposed, out of the window
    // it is left in.
    #[comptime]
    match left {
        ComptimeOption::Some(window) => {
            leave_score_gradient(&gradients, window, score_gradient_levels)
        }
        ComptimeOption::None => {}
    }
}

/// The held gradient against the score, `gradients`, drained into the plane's part of `window`,
/// for a share of the query's gradient to read; the plane meets once it lands.
#[cube]
fn leave_score_gradient(gradients: &Tile, window: &Tile, #[comptime] levels: Vec<Level>) {
    // The window on the gradient's grid is the plane's part of `window`: drained at the depth the
    // gradient sits.
    gradients.drained_into(&window.with_levels(1usize, levels));
    sync_plane();
}
