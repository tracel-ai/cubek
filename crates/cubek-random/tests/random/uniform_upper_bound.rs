use cubecl::num_traits::ToPrimitive;
use cubecl::{prelude::*, std::tensor::TensorHandle};
use cubek_random::*;

/// A uniform draw never writes its upper bound, where the element steps by one around it and so
/// rounds half the interval up to it: every value is the lower bound.
#[test]
fn values_stay_below_an_upper_bound_the_element_rounds_to() {
    let lower = ToPrimitive::to_f32(&TestDType::EPSILON).unwrap().recip();
    let client = cubecl::test_device().client();
    let output = TensorHandle::empty(&client, vec![64, 64], TestDType::elem_type_native());

    random_uniform(
        &client,
        lower,
        lower + 1.0,
        output.clone().binding(),
        TestDType::elem_type_native(),
        0,
    )
    .unwrap();

    let output_data = client.read_one_unchecked_tensor(output.into_copy_descriptor());
    let values = TestDType::from_bytes(&output_data);
    let above = values
        .iter()
        .filter(|value| ToPrimitive::to_f32(*value) != Some(lower))
        .count();
    assert_eq!(above, 0, "{above} values above {lower}");
}
