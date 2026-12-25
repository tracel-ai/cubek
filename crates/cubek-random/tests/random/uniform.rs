use cubecl::{prelude::*, std::tensor::TensorHandle};
use cubek_random::*;

#[test]
fn values_all_within_interval_uniform() {
    let shape = &[24, 24];

    let output_data = get_random_uniform_data(shape, 5., 17.);

    for e in output_data {
        assert!((5. ..17.).contains(&e), "Not in range, got {}", e);
    }
}

#[test]
fn at_least_one_value_per_bin_uniform() {
    let shape = &[64, 64];

    let output_data = get_random_uniform_data(shape, -5., 10.);

    let stats = calculate_bin_stats(&output_data, 3, -5., 10.);
    assert!(stats[0].count >= 1);
    assert!(stats[1].count >= 1);
    assert!(stats[2].count >= 1);
}

#[test]
fn runs_test() {
    let shape = &[512, 512];

    let output_data = get_random_uniform_data(shape, 0., 1.);

    assert_wald_wolfowitz_runs_test(&output_data, 0., 1.);
}

/// Every component of a vector draws its own stream.
///
/// A state seeded per unit rather than per component leaves the components of one vector
/// repeating a single value, which the distribution tests still accept: the values are
/// uniform, there are just `line_size` times fewer of them. The row length is a
/// multiple of every line size a device can pick, so the whole output is written by
/// full vectors.
#[test]
fn neighbouring_values_are_drawn_apart() {
    let shape = &[512, 512];

    let output_data = get_random_uniform_data(shape, 0., 1.);
    let repeats = output_data.windows(2).filter(|w| w[0] == w[1]).count();

    assert!(
        repeats < output_data.len() / 1000,
        "{repeats} of {} neighbours are equal",
        output_data.len()
    );
}

#[test]
fn at_least_one_value_per_bin_int_uniform() {
    let shape = &[64, 64];
    let output_data = get_random_uniform_data(shape, -10., 10.);

    assert_at_least_one_value_per_bin(&output_data, 10, -10., 10.);
}

/// Every integer of an interval reaching below zero is drawn as often as the others, its lower
/// bound included.
#[test]
fn signed_integers_are_drawn_evenly_below_zero() {
    let shape = &[256, 256];

    for (low, high) in [(-3, 3), (-6, -1), (0, 5)] {
        let output_data = get_random_uniform_data_of::<i32>(shape, low as f32, high as f32);

        let counts: Vec<usize> = (low..high)
            .map(|value| output_data.iter().filter(|&&drawn| drawn == value).count())
            .collect();
        let expected = output_data.len() / counts.len();

        assert_eq!(
            counts.iter().sum::<usize>(),
            output_data.len(),
            "a value lies outside [{low}, {high})"
        );
        assert!(
            counts.iter().all(|&c| c.abs_diff(expected) < expected / 10),
            "[{low}, {high}) drew each integer {counts:?} times, expected about {expected}"
        );
    }
}

fn get_random_uniform_data(shape: &[usize], lower_bound: f32, upper_bound: f32) -> Vec<TestDType> {
    get_random_uniform_data_of::<TestDType>(shape, lower_bound, upper_bound)
}

fn get_random_uniform_data_of<E: CubeElement + Scalar>(
    shape: &[usize],
    lower_bound: f32,
    upper_bound: f32,
) -> Vec<E> {
    let client = cubecl::test_device().client();
    let output = TensorHandle::empty(&client, shape.to_vec(), E::elem_type_native());

    random_uniform(
        &client,
        lower_bound,
        upper_bound,
        output.clone().binding(),
        E::elem_type_native(),
        0,
    )
    .unwrap();

    let output_data = client.read_one_unchecked_tensor(output.into_copy_descriptor());
    let output_data = E::from_bytes(&output_data);

    output_data.to_owned()
}
