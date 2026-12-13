use crate::base::random;
use crate::kernels::RandomStrategy;
use cubecl::ir::FloatKind;
use cubecl::prelude::*;
use cubecl::tile::launch::Decline;
use cubek_microkernel::random::{Uniform, UniformArgsLaunch};

/// `out` filled with values spread evenly over `[lower_bound, upper_bound)`, drawn off `seed`.
///
/// # Assumptions
///
/// - `dtype` is the element `out`'s buffer stores.
/// - `lower_bound` is below `upper_bound`, and both are finite in `dtype`.
///
/// # Guarantees
///
/// - Every value written is below `upper_bound`.
///
/// # Errors
///
/// [`Decline::Unserved`] where `dtype` is `bool` or a float of eight bits or fewer, whose values
/// a draw kept below `upper_bound` does not lie on; otherwise as
/// [`random_normal`](crate::random_normal).
pub fn random_uniform(
    client: &Client,
    lower_bound: f32,
    upper_bound: f32,
    out: TensorBinding,
    dtype: ElemType,
    seed: u64,
) -> Result<(), Decline> {
    random_uniform_with_strategy(
        client,
        lower_bound,
        upper_bound,
        out,
        dtype,
        RandomStrategy::Selected,
        seed,
    )
}

pub(crate) fn random_uniform_with_strategy(
    client: &Client,
    lower_bound: f32,
    upper_bound: f32,
    out: TensorBinding,
    dtype: ElemType,
    strategy: RandomStrategy,
    seed: u64,
) -> Result<(), Decline> {
    unserved(dtype)?;
    let args = UniformArgsLaunch::new(lower_bound, upper_bound);
    random::<Uniform>(client, args, out, dtype, strategy, seed)
}

/// Why no uniform draw is written in `element`: `bool`, or a float of eight bits or fewer, whose
/// values the clamp below the upper bound does not step through.
fn unserved(element: ElemType) -> Result<(), Decline> {
    match element {
        ElemType::Bool => Err(Decline::Unserved {
            why: "a uniform draw writes no bool",
        }),
        ElemType::Float(FloatKind::E2M1 | FloatKind::E2M1x2) => Err(Decline::Unserved {
            why: "a uniform draw writes no e2m1",
        }),
        ElemType::Float(FloatKind::E2M3) => Err(Decline::Unserved {
            why: "a uniform draw writes no e2m3",
        }),
        ElemType::Float(FloatKind::E3M2) => Err(Decline::Unserved {
            why: "a uniform draw writes no e3m2",
        }),
        ElemType::Float(FloatKind::E4M3) => Err(Decline::Unserved {
            why: "a uniform draw writes no e4m3",
        }),
        ElemType::Float(FloatKind::E5M2) => Err(Decline::Unserved {
            why: "a uniform draw writes no e5m2",
        }),
        ElemType::Float(FloatKind::UE8M0) => Err(Decline::Unserved {
            why: "a uniform draw writes no ue8m0",
        }),
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::std::tensor::TensorHandle;

    /// A uniform draw into `bool` or a float of eight bits or fewer declines before it launches,
    /// naming the element.
    #[test]
    fn a_uniform_draw_declines_bool_and_every_float_of_eight_bits_or_fewer() {
        let client = cubecl::test_device().client();
        let elements = [
            (ElemType::Bool, "bool"),
            (ElemType::Float(FloatKind::E2M1), "e2m1"),
            (ElemType::Float(FloatKind::E2M1x2), "e2m1"),
            (ElemType::Float(FloatKind::E2M3), "e2m3"),
            (ElemType::Float(FloatKind::E3M2), "e3m2"),
            (ElemType::Float(FloatKind::E4M3), "e4m3"),
            (ElemType::Float(FloatKind::E5M2), "e5m2"),
            (ElemType::Float(FloatKind::UE8M0), "ue8m0"),
        ];
        for (element, name) in elements {
            let output = TensorHandle::empty(&client, vec![4], element).binding();
            let declined = random_uniform(&client, 0.0, 1.0, output, element, 0);
            assert!(
                matches!(declined, Err(Decline::Unserved { why }) if why.ends_with(name)),
                "{element:?} gave {declined:?}"
            );
        }
    }
}
