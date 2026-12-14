use super::UnitKeyGradientMicrokernel;
use crate::attention::{Q, StepRange};
use crate::attention_backward::base::drain_scaled;
use cubecl::tile::{Region, Semiring, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// One unit's keys of one key head:
/// `value_gradient = Σ_{g, q} probabilities · out_gradient` and
/// `key_gradient = scale · Σ_{g, q} probabilities ⊙ (value · out_gradientᵀ − delta) · query`, the
/// scores held keys first, summed in `EA`, the probabilities read back from each query's
/// `logsumexp`. Each head of the group walks `steps` of its queries: queries outside `steps` see
/// none of the unit's keys.
///
/// `keys` is the region the unit owns, its walk the heads of the group and theirs the steps of
/// queries; every tile is already windowed to it. The bias is where the masking lies, read at each
/// score's own coordinates.
///
/// # Assumptions
///
/// For every head of `keys.walk()`, `steps.first_step + steps.step_count <= head.walk().total()`,
/// and every tile is windowed to `keys`.
///
/// # Guarantees
///
/// Writes the unit's accumulated key and value gradients into `key_gradient` and `value_gradient`.
#[cube]
pub fn unit_key_gradient<EA: Float>(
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
    #[comptime] microkernel: UnitKeyGradientMicrokernel,
) {
    let mut key_sum = key_gradient.register_accumulator::<EA>(
        bias,
        query,
        microkernel.key_gradient.software_matmul(),
        Semiring::SumProd,
    );

    key_sum.zero();
    let mut value_sum = value_gradient.register_accumulator::<EA>(
        bias,
        out_gradient,
        microkernel.value_gradient.software_matmul(),
        Semiring::SumProd,
    );

    value_sum.zero();
    for head in keys.walk() {
        let queries = head.walk();

        for step in queries.range(steps.first_step, steps.step_count) {
            let (query, key, value) = (query.at(&step), key.at(&step), value.at(&step));
            let (out_gradient, bias) = (out_gradient.at(&step), bias.at(&step));
            let (logsumexp, delta) = (logsumexp.at(&step), delta.at(&step));

            let mut score = bias.register_accumulator::<EA>(
                &key,
                &query,
                microkernel.score.software_matmul(),
                Semiring::SumProd,
            );

            score.zero();
            for depth in step.walk() {
                microkernel
                    .score
                    .runtime()
                    .matmul(&depth, &score, &key, &query);
            }

            score.along(Q).probabilities::<EA>(scale, &bias, &logsumexp);

            let step_value_sum = value_sum.at(&step);
            for depth in step.walk() {
                microkernel.value_gradient.runtime().matmul(
                    &depth,
                    &step_value_sum,
                    &score,
                    &out_gradient,
                );
            }

            let mut gradient = bias.register_accumulator::<EA>(
                &value,
                &out_gradient,
                microkernel.score_gradient.software_matmul(),
                Semiring::SumProd,
            );

            gradient.zero();
            for depth in step.walk() {
                microkernel.score_gradient.runtime().matmul(
                    &depth,
                    &gradient,
                    &value,
                    &out_gradient,
                );
            }

            gradient
                .along(Q)
                .softmax_gradient::<EA>(&score.along(Q), &delta);

            let step_key_sum = key_sum.at(&step);
            for depth in step.walk() {
                microkernel
                    .key_gradient
                    .runtime()
                    .matmul(&depth, &step_key_sum, &gradient, &query);
            }
        }
    }

    drain_scaled::<EA>(&key_sum, key_gradient, scale, microkernel.seq_kv());
    value_sum.drained_into(value_gradient);
}
