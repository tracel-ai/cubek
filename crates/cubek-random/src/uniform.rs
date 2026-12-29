use crate::base::random;
use crate::kernels::RandomStrategy;
use cubecl::prelude::*;
use cubecl::tile::launch::Decline;
use cubek_std::operand::PrngDistribution;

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
/// a draw kept below `upper_bound` does not lie on, and `out` holds a value; otherwise as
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
    random(
        client,
        PrngDistribution::Uniform,
        [lower_bound, upper_bound],
        out,
        dtype,
        strategy,
        seed,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::FloatKind;
    use cubecl::std::tensor::TensorHandle;

    /// A uniform draw into `bool` or a float of eight bits or fewer declines in preparation,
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

    /// An empty output takes no draw, whatever its element: it returns before any launch.
    #[test]
    fn an_empty_output_takes_no_draw_even_in_an_element_it_declines() {
        let client = cubecl::test_device().client();
        let element = ElemType::Float(FloatKind::E4M3);
        let output = TensorHandle::empty(&client, vec![0, 4], element).binding();
        assert_eq!(
            random_uniform(&client, 0.0, 1.0, output, element, 0),
            Ok(())
        );
    }
}
