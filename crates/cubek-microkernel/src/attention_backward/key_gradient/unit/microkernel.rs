use super::base::UnitKeyGradientMicrokernel;
use crate::attention::Q;
use crate::attention_backward::drain_scaled;
use crate::matmul::unit::unit_registers_microkernel;
use cubecl::tile::stage::Pipelining;
use cubecl::tile::{Region, Semiring, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// One unit's keys of one key head:
/// `value_gradient = Σ_{g, q} probabilities · out_gradient` and
/// `key_gradient = scale · Σ_{g, q} probabilities ⊙ (value · out_gradientᵀ − delta) · query`, the
/// scores held keys first, summed in `EA`, the probabilities read back from each query's
/// `logsumexp`. Each head of the group walks its steps of queries from `first_step` on: the
/// queries before it see none of the unit's keys.
///
/// `keys` is the region the unit owns, its walk the heads of the group and theirs the steps of
/// queries; every tile is already windowed to it. The bias is where the masking lies, read at each
/// score's own coordinates.
#[cube]
pub fn unit_key_gradient_microkernel<EA: Float>(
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
    first_step: usize,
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

        // The queries from `first_step` to the head's last: a range takes its count of steps, so
        // the steps before the first are not walked past the end. A key past every query takes
        // none.
        let first = first_step.min(queries.total());
        let steps = queries.total() - first;

        for step in queries.range(first, steps) {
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
                unit_registers_microkernel(&depth, &score, &key, &query, Pipelining::SINGLE);
            }

            score.along(Q).probabilities::<EA>(scale, &bias, &logsumexp);

            let step_value_sum = value_sum.at(&step);
            for depth in step.walk() {
                unit_registers_microkernel(
                    &depth,
                    &step_value_sum,
                    &score,
                    &out_gradient,
                    Pipelining::SINGLE,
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
                unit_registers_microkernel(
                    &depth,
                    &gradient,
                    &value,
                    &out_gradient,
                    Pipelining::SINGLE,
                );
            }

            gradient
                .along(Q)
                .softmax_gradient::<EA>(&score.along(Q), &delta);

            let step_key_sum = key_sum.at(&step);
            for depth in step.walk() {
                unit_registers_microkernel(
                    &depth,
                    &step_key_sum,
                    &gradient,
                    &query,
                    Pipelining::SINGLE,
                );
            }
        }
    }

    drain_scaled::<EA>(&key_sum, key_gradient, scale, microkernel.seq_kv());
    value_sum.drained_into(value_gradient);
}
