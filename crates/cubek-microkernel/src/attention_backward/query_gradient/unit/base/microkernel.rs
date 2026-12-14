use super::UnitQueryGradientMicrokernel;
use crate::attention::{S, StepRange};
use crate::attention_backward::base::drain_scaled;
use cubecl::tile::{Region, Semiring, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// One unit's queries of one head: `delta = Σ_dv out_gradient · out`, then
/// `query_gradient = scale · Σ_s probabilities ⊙ (out_gradient · valueᵀ − delta) · key` over
/// `steps` of the queries' walk through `S`, summed in `EA`, the probabilities read back from each
/// query's `logsumexp`.
///
/// `queries` is the region the unit owns, its walk the steps of keys; every tile is already
/// windowed to it. The bias is where the masking lies, read at each score's own coordinates. The
/// dot product is written before the walk, for the keys' walk to read.
///
/// # Assumptions
///
/// `steps.first_step + steps.step_count <= queries.walk().total()` and every tile is windowed to
/// `queries`.
///
/// # Guarantees
///
/// Writes the unit's output-gradient dot product into `delta` and its accumulated query gradient
/// into `query_gradient`.
#[cube]
pub fn unit_query_gradient<EA: Float>(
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
    #[comptime] microkernel: UnitQueryGradientMicrokernel,
) {
    // A tile's clone is a handle to the same cells: the dot product lands in `delta`.
    let mut delta = delta.clone();
    delta.dot::<EA>(out_gradient, out);

    let mut sum = query_gradient.register_accumulator::<EA>(
        bias,
        key,
        microkernel.query_gradient.software_matmul(),
        Semiring::SumProd,
    );

    sum.zero();
    for step in queries.walk().range(steps.first_step, steps.step_count) {
        let (query, key, value) = (query.at(&step), key.at(&step), value.at(&step));
        let (out_gradient, bias) = (out_gradient.at(&step), bias.at(&step));

        let mut score = bias.register_accumulator::<EA>(
            &query,
            &key,
            microkernel.score.software_matmul(),
            Semiring::SumProd,
        );

        score.zero();
        for depth in step.walk() {
            microkernel
                .score
                .runtime()
                .matmul(&depth, &score, &query, &key);
        }

        score.along(S).probabilities::<EA>(scale, &bias, logsumexp);

        let mut gradient = bias.register_accumulator::<EA>(
            &out_gradient,
            &value,
            microkernel.score_gradient.software_matmul(),
            Semiring::SumProd,
        );

        gradient.zero();
        for depth in step.walk() {
            microkernel
                .score_gradient
                .runtime()
                .matmul(&depth, &gradient, &out_gradient, &value);
        }

        gradient
            .along(S)
            .softmax_gradient::<EA>(&score.along(S), &delta);

        let step_sum = sum.at(&step);
        for depth in step.walk() {
            microkernel
                .query_gradient
                .runtime()
                .matmul(&depth, &step_sum, &gradient, &key);
        }
    }

    drain_scaled::<EA>(&sum, query_gradient, scale, microkernel.seq_q());
}
