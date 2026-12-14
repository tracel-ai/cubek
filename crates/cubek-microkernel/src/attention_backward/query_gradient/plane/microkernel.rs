use super::base::PlaneQueryGradientMicrokernel;
use crate::attention::{G, Q, S, StepRange};
use crate::attention_backward::{ScoreWindows, drain_scaled};
use crate::matmul::MatmulOperands;
use crate::matmul::plane::plane_fragment_microkernel;
use cubecl::tile::stage::{FragmentLoads, Pipelining};
use cubecl::tile::{Level, Region, Semiring, Space, StageStorage, Stages, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// One plane's queries of one head: `delta = Σ_dv out_gradient · out`, then
/// `query_gradient = scale · Σ_s probabilities ⊙ (out_gradient · valueᵀ − delta) · key` over
/// `steps` of the queries' walk through `S`, summed in `EA`, the probabilities read back from each
/// query's `logsumexp`.
///
/// The plane stages its query and the output's gradient once, as its own copies, and its keys and
/// values a stage at a time, as many stages in flight as `pipelining` says. Its scores, its gradient
/// against the probabilities and that gradient cast to `ES` lie in windows of its own, met on
/// `sync_plane`. Every tile is windowed to `queries`; `planes` is how many planes along the
/// queries share the cube, which its own grids are placed under. The dot product is written
/// before the walk, for the keys' walk to read.
///
/// # Assumptions
///
/// All units in the plane execute uniformly, `planes > 0`,
/// `steps.first_step + steps.step_count <= queries.walk().total()`, and every tile is windowed to
/// `queries`.
///
/// # Guarantees
///
/// Writes the plane's output-gradient dot product into `delta` and its accumulated query gradient
/// into `query_gradient`.
#[cube]
pub fn plane_fragment_query_gradient_microkernel<EA: Float, ES: Float>(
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
    steps: StepRange,
    scale: EA,
    #[comptime] microkernel: PlaneQueryGradientMicrokernel,
    #[comptime] pipelining: Pipelining,
    #[comptime] planes: usize,
) {
    // A tile's clone is a handle to the same cells: the dot product lands in `delta`.
    let mut delta = delta.clone();
    delta.dot::<EA>(out_gradient, out);

    let walk = queries.walk().range(steps.first_step, steps.step_count);

    // The query and the output's gradient span no key: staged once, before the walk.
    let mut staged_query = query.stage_for(&walk, StageStorage::STRIDED, None);
    staged_query.copy_from(query);
    let mut staged_out_gradient = out_gradient.stage_for(&walk, StageStorage::STRIDED, None);
    staged_out_gradient.copy_from(out_gradient);

    let windows =
        ScoreWindows::held_or_open::<EA, ES>(&walk, comptime!(vec![G, Q, S]), microkernel.holder());
    let gradient = ScoreWindows::cast_box::<EA>(
        &windows,
        &walk,
        comptime!(vec![G, Q, S]),
        &staged_out_gradient,
    );
    let sum =
        PlaneQueryGradientMicrokernel::open_sum::<EA>(query_gradient, &gradient, key, microkernel);

    // The query, the output's gradient and the dot products land before any is read.
    sync_plane();

    let mut stages = Stages::smem(&walk, key, value, StageStorage::STRIDED, pipelining, None);

    stages.walk(walk, |slot, stage| {
        let bias = bias.at(stage);
        slot.consume(|key, value| {
            PlaneQueryGradientMicrokernel::step::<EA, ES>(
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

#[cube]
impl PlaneQueryGradientMicrokernel {
    /// The sum every stage's query gradient adds into, at `EA`, opened at zero on `query_gradient`
    /// against what each stage contracts with the keys, `gradient`
    /// ([`ScoreWindows::cast_box`]), with the scratch its scale bounces through.
    pub(crate) fn open_sum<EA: Float>(
        query_gradient: &Tile,
        gradient: &Tile,
        key: &Tile,
        #[comptime] microkernel: Self,
    ) -> Tile {
        let mut sum = query_gradient
            .accumulator::<EA>(gradient, key, Semiring::SumProd)
            .with_scratch(microkernel.sum_scratch());
        sum.zero();
        sum
    }

    /// One stage of one plane's queries: their scores against the stage's keys, the probabilities
    /// read back from `logsumexp`, the gradient against them from the stage's values, the gradient
    /// against the scores from `delta`, and its product with the keys added into `sum`.
    ///
    /// `stage` is the plane's region of the stage; every tile is windowed to the plane. The levels
    /// are each window's own grid under the walker's planes, which a window is placed in.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step<EA: Float, ES: Float>(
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
        #[comptime] microkernel: Self,
        #[comptime] score_levels: Vec<Level>,
        #[comptime] score_gradient_levels: Vec<Level>,
        #[comptime] fragments: FragmentLoads,
    ) {
        #[comptime]
        match windows {
            ComptimeOption::Some(windows) => Self::window_step::<EA>(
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
                score_levels,
                score_gradient_levels,
                fragments,
            ),
            ComptimeOption::None => Self::held_step::<EA, ES>(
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

    /// [`step`](Self::step) with the score and the gradient against its probabilities in the
    /// plane's windows, met on `sync_plane` around each.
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
        #[comptime] score_levels: Vec<Level>,
        #[comptime] score_gradient_levels: Vec<Level>,
        #[comptime] fragments: FragmentLoads,
    ) {
        let (scores, gradients) = (&windows.scores, &windows.gradients);

        ScoreWindows::contract_into::<EA>(scores, query, key, score_levels, fragments);

        // The scores' cells were stored in the fragments' layout; the softmax reads them by rows.
        sync_plane();

        scores.along(S).probabilities::<EA>(scale, bias, logsumexp);

        ScoreWindows::contract_into::<EA>(
            gradients,
            out_gradient,
            value,
            score_gradient_levels,
            fragments,
        );

        // The probabilities and the gradient against them land before both are read.
        sync_plane();

        gradients
            .along(S)
            .softmax_gradient::<EA>(&scores.along(S), delta);

        sync_plane();

        let mut cast = windows.cast.clone();
        cast.copy_cast_from(gradients);

        // The gradient lands before the fragments load it.
        sync_plane();

        // A tile's clone is a handle to the same cells: the shared microkernel reads the gradient
        // and adds into the sum through it.
        plane_fragment_microkernel(
            stage,
            &sum.clone(),
            &cast,
            key,
            None,
            MatmulOperands::AS_BOUND,
            fragments,
        );
    }

    /// [`step`](Self::step) with the score and the gradient against its probabilities held in their
    /// own fragments, the registers of the units that hold them, queries first: the probabilities
    /// and the gradient against the score taken in place, each row reading its query's logsumexp
    /// and dot product, and the gradient cast in its registers as the `A` of the query's gradient,
    /// read in runs of its cells along the stage's keys. Nothing passes through shared memory, so
    /// the plane meets on nothing.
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
        #[comptime] microkernel: Self,
        #[comptime] score_levels: Vec<Level>,
        #[comptime] score_gradient_levels: Vec<Level>,
        #[comptime] fragments: FragmentLoads,
    ) {
        let space = comptime!(Space::new(&[
            (G, 1),
            (Q, microkernel.seq_q()),
            (S, microkernel.seq_kv())
        ]));

        let scores =
            ScoreWindows::contract_held::<EA>(query, key, space.clone(), score_levels, fragments);

        scores.along(S).probabilities::<EA>(scale, bias, logsumexp);

        let gradients = ScoreWindows::contract_held::<EA>(
            out_gradient,
            value,
            space,
            score_gradient_levels,
            fragments,
        );

        gradients
            .along(S)
            .softmax_gradient::<EA>(&scores.along(S), delta);

        plane_fragment_microkernel(
            stage,
            sum,
            &gradients.cast::<ES>(),
            key,
            None,
            MatmulOperands::AS_BOUND,
            fragments,
        );
    }
}
