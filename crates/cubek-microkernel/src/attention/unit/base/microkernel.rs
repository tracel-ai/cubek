use crate::attention::{DV, S, StepRange};
use crate::matmul::unit::UnitRegistersMatmulMicrokernel;
use cubecl::tile::ops::softmax::OnlineSoftmax;
use cubecl::tile::{Region, Semiring, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// The body of [`UnitAttentionMicrokernel::attention`](super::UnitAttentionMicrokernel::attention):
/// each step taken into the rows by `unit_attention_step`, then the rows normalized and drained.
/// The scale each side shares whole is factored out of it ([`Tile::factor`]) and applied once: the
/// keys' to every score the softmax reads, the values' to the output as it drains.
#[cube]
pub fn unit_attention_microkernel<EA: Float>(
    rows: &Region,
    out: &Tile,
    logsumexp: &ComptimeOption<Tile>,
    sinks: &ComptimeOption<Tile>,
    query: &Tile,
    key: &Tile,
    value: &Tile,
    bias: &Tile,
    steps: StepRange,
    scale: EA,
    #[comptime] score_product: UnitRegistersMatmulMicrokernel,
    #[comptime] value_product: UnitRegistersMatmulMicrokernel,
) {
    let value_matmul = value_product.software_matmul();
    let (value, value_scale) = value.factor();
    let mut sum = out.register_accumulator::<EA>(bias, &value, value_matmul, Semiring::SumProd);
    sum.zero();

    let mut softmax = OnlineSoftmax::<EA>::along(bias, S);

    for step in rows.walk().range(steps.first_step, steps.step_count) {
        unit_attention_step::<EA>(
            &step,
            &mut sum.at(&step),
            &mut softmax,
            &query.at(&step),
            &key.at(&step),
            &value.at(&step),
            &bias.at(&step),
            scale,
            score_product,
            value_product,
        );
    }

    let recip = #[comptime]
    match sinks {
        ComptimeOption::Some(sinks) => softmax.recip_l_with_sinks(bias, sinks),
        ComptimeOption::None => softmax.recip_l(),
    };
    sum.along(DV).mul(&recip);
    sum.mul(&value_scale).drained_into(out);

    #[comptime]
    match logsumexp {
        ComptimeOption::Some(logsumexp) => softmax.store_logsumexp(bias, &mut logsumexp.clone()),
        ComptimeOption::None => {}
    }
}

/// One step of keys taken into a unit's rows: the step's score opened over it and contracted, the
/// softmax taking it in, and the value adding the probabilities against the step's values into
/// the rows' `sum`, both multiplications by the shared unit microkernel.
///
/// `step` is the unit's region of the step, its walk the score's walk through `D`, one step of the
/// whole head dim, which holds the step's keys whole for the value too; `sum`, `query`, `key`,
/// `value` and `bias` are windowed to it, wherever the keys and values lie. The keys' per-tensor
/// scale is taken out of them, and the softmax reads the score under it.
#[cube]
fn unit_attention_step<EA: Float>(
    step: &Region,
    sum: &mut Tile,
    softmax: &mut OnlineSoftmax<EA>,
    query: &Tile,
    key: &Tile,
    value: &Tile,
    bias: &Tile,
    scale: EA,
    #[comptime] score_product: UnitRegistersMatmulMicrokernel,
    #[comptime] value_product: UnitRegistersMatmulMicrokernel,
) {
    let score_matmul = score_product.software_matmul();
    let mut score = bias.register_accumulator::<EA>(query, key, score_matmul, Semiring::SumProd);
    score.zero();
    let (key, key_scale) = key.factor();

    for depth in step.walk() {
        score_product.runtime().matmul(&depth, &score, query, &key);
    }

    let correction = softmax.step(&score.mul(&key_scale), bias, scale);
    sum.along(DV).mul(&correction);

    // A tile's clone is a handle to the same cells: the shared microkernel adds into the sum
    // through it.
    for depth in step.walk() {
        value_product
            .runtime()
            .matmul(&depth, &sum.clone(), &score, value);
    }
}
