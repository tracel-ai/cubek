//! Public random draw entry points (`random_uniform`, `random_normal`, `random_bernoulli`,
//! `seed`, `next_seed`) delegating to `cubek-compose`.

use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::prelude::TensorBinding;
use cubecl::tile::launch::Decline;
use cubecl_environment::{rand::get_seeded_rng, sync::Mutex};
use cubek_compose::{ComposedOp, GraphInputs, Strategy};
use cubek_std::Hardware;
use cubek_std::tensor::PlainTensor;
use rand::{RngExt, SeedableRng, rngs::StdRng};

use crate::microkernel::RandomMicrokernelSet;
use crate::problem::{RandomProblem, RandomTransform};

static SEED: Mutex<Option<StdRng>> = Mutex::new(None);

/// Resets the convenience generator used by [`next_seed`].
pub fn seed(seed: u64) {
    *SEED.lock() = Some(StdRng::seed_from_u64(seed));
}

/// Reserves a seed for one operation.
pub fn next_seed() -> u64 {
    SEED.lock().get_or_insert_with(get_seeded_rng).random()
}

/// Fill `out` with values spread evenly over `[lower_bound, upper_bound)`, drawn from `seed`.
///
/// # Errors
///
/// Declines `bool` and floats of 8 bits or fewer when `out` is non-empty, or if planning fails.
pub fn random_uniform(
    client: &Client,
    lower_bound: f32,
    upper_bound: f32,
    out: TensorBinding,
    dtype: ElemType,
    seed: u64,
) -> Result<(), Decline> {
    if out.shape.contains(&0) {
        return Ok(());
    }
    if let Some(why) = uniform_decline_reason(dtype) {
        return Err(Decline::Unserved { why });
    }
    launch_draw(
        client,
        out,
        dtype,
        RandomTransform::Uniform,
        seed,
        lower_bound,
        upper_bound,
    )
}

/// Fill `out` with normal draws of `mean` and standard deviation `std`, drawn from `seed`.
///
/// # Errors
///
/// Returns [`Decline`] if planning or launch fails.
pub fn random_normal(
    client: &Client,
    mean: f32,
    std: f32,
    out: TensorBinding,
    dtype: ElemType,
    seed: u64,
) -> Result<(), Decline> {
    if out.shape.contains(&0) {
        return Ok(());
    }
    launch_draw(client, out, dtype, RandomTransform::Normal, seed, mean, std)
}

/// Fill `out` with `1` at `probability` and `0` otherwise, drawn from `seed`.
///
/// # Errors
///
/// Returns [`Decline`] if planning or launch fails.
pub fn random_bernoulli(
    client: &Client,
    probability: f32,
    out: TensorBinding,
    dtype: ElemType,
    seed: u64,
) -> Result<(), Decline> {
    if out.shape.contains(&0) {
        return Ok(());
    }
    launch_draw(
        client,
        out,
        dtype,
        RandomTransform::Bernoulli,
        seed,
        probability,
        0.0,
    )
}

fn uniform_decline_reason(dtype: ElemType) -> Option<&'static str> {
    match dtype {
        ElemType::Bool => Some("uniform draw does not serve bool"),
        ElemType::Float(FloatKind::E2M1 | FloatKind::E2M1x2) => {
            Some("uniform draw does not serve e2m1")
        }
        ElemType::Float(FloatKind::E2M3) => Some("uniform draw does not serve e2m3"),
        ElemType::Float(FloatKind::E3M2) => Some("uniform draw does not serve e3m2"),
        ElemType::Float(FloatKind::E4M3) => Some("uniform draw does not serve e4m3"),
        ElemType::Float(FloatKind::E5M2) => Some("uniform draw does not serve e5m2"),
        ElemType::Float(FloatKind::UE8M0) => Some("uniform draw does not serve ue8m0"),
        _ => None,
    }
}

fn launch_draw(
    client: &Client,
    mut out: TensorBinding,
    dtype: ElemType,
    transform: RandomTransform,
    seed_val: u64,
    param0: f32,
    param1: f32,
) -> Result<(), Decline> {
    let total: usize = out.shape.iter().product();
    if total == 0 {
        return Ok(());
    }
    out.shape = vec![total].into();
    out.strides = vec![1].into();
    let plain = PlainTensor::new(out, dtype);

    let seeds: [u32; 2] = StdRng::seed_from_u64(seed_val).random();
    // Keep seed values exact in f32 mantissa (24-bit) so cast back to u32 on device is lossless.
    let s0 = (seeds[0] & 0x00ff_ffff) as f32;
    let s1 = (seeds[1] & 0x00ff_ffff) as f32;

    let problem = RandomProblem {
        len: total,
        elem: dtype,
        transform,
    };
    let hw = Hardware::from_client(client);
    let op = ComposedOp::<RandomTransform, RandomMicrokernelSet>::new(problem.composition())
        .map_err(|_| Decline::Unserved {
            why: "invalid random composition",
        })?;
    let inputs = GraphInputs::new(Vec::new(), vec![plain]).with_scalars(vec![s0, s1, param0, param1]);
    op.launch(client, &hw, &Strategy::Heuristic, &inputs)
}
