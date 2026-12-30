use crate::base::random;
use crate::kernels::RandomStrategy;
use cubecl::prelude::*;
use cubecl::tile::launch::Decline;
use cubek_std::operand::PrngDistribution;

/// `out` filled with `1` at probability `probability` and `0` otherwise, drawn off `seed`.
///
/// # Assumptions
///
/// - `dtype` is the element `out`'s buffer stores.
/// - `probability` lies in `[0, 1]`.
///
/// # Errors
///
/// As [`random_normal`](crate::random_normal).
pub fn random_bernoulli(
    client: &Client,
    probability: f32,
    out: TensorBinding,
    dtype: ElemType,
    seed: u64,
) -> Result<(), Decline> {
    random_bernoulli_with_strategy(
        client,
        probability,
        out,
        dtype,
        RandomStrategy::Selected,
        seed,
    )
}

pub(crate) fn random_bernoulli_with_strategy(
    client: &Client,
    probability: f32,
    out: TensorBinding,
    dtype: ElemType,
    strategy: RandomStrategy,
    seed: u64,
) -> Result<(), Decline> {
    random(
        client,
        PrngDistribution::Bernoulli,
        [probability, 0.0],
        out,
        dtype,
        strategy,
        seed,
    )
}
