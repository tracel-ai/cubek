//! The nearest backward: every output gradient summed into the input cell its sample rounds to,
//! under both roundings.

use cubecl::ir::{ElemType, FloatKind};
use cubek_interpolate::definition::{InterpolateMode, InterpolateOptions, NearestMode};
use cubek_interpolate::interpolate_backward;
use cubek_test_utils::{
    HostData, HostDataType, ScopeChecker, TestInput, TestOutcome, ValidationResult,
    supports_f16_arithmetic,
};

use crate::interpolate::backward::{Backward, BackwardCase};

/// Flooring, corners aligned: the options every geometry starts from.
const FLOOR: InterpolateOptions = InterpolateOptions {
    mode: InterpolateMode::Nearest(NearestMode::Floor),
    align_corners: true,
};

/// Every geometry, flooring.
const GEOMETRIES: [BackwardCase; 5] = [
    // An identity, an upsample, a downsample and a resize to another aspect.
    BackwardCase {
        options: FLOOR,
        input: [4, 4],
        out_gradient: [2, 4, 4, 16],
        seed: 5678,
        range: [-1.0, 1.0],
    },
    BackwardCase {
        options: FLOOR,
        input: [4, 4],
        out_gradient: [2, 10, 10, 2],
        seed: 1234,
        range: [-10.0, 10.0],
    },
    BackwardCase {
        options: FLOOR,
        input: [4, 4],
        out_gradient: [2, 2, 2, 2],
        seed: 91011,
        range: [-100.0, 100.0],
    },
    BackwardCase {
        options: FLOOR,
        input: [4, 4],
        out_gradient: [2, 8, 16, 2],
        seed: 25,
        range: [-1.0, 1.0],
    },
    // The other coordinate transform.
    BackwardCase {
        options: InterpolateOptions {
            align_corners: false,
            ..FLOOR
        },
        input: [4, 4],
        out_gradient: [2, 16, 16, 2],
        seed: 122,
        range: [-10.0, 10.0],
    },
];

/// Every geometry under both roundings, flooring and exact.
#[test]
fn every_nearest_geometry_matches_the_reference() {
    let cases: Vec<_> = GEOMETRIES
        .into_iter()
        .flat_map(|case| {
            case.under([NearestMode::Floor, NearestMode::Exact].map(|rounding| {
                InterpolateOptions {
                    mode: InterpolateMode::Nearest(rounding),
                    ..case.options
                }
            }))
        })
        .collect();
    Backward.check(cases);
}

/// A gradient of ones counts the output columns sampling each input column. The bounds multiply the
/// column by the output width, up to 15000, where an f16 steps by 8.
#[test]
fn an_f16_nearest_gradient_gathers_every_output_column_once() {
    let client = cubecl::test_device().client();
    if !supports_f16_arithmetic(&client) {
        TestOutcome::Validated(ValidationResult::Skipped(
            "the test device lacks f16 arithmetic".to_string(),
        ))
        .enforce();
        return;
    }
    let dtype = ElemType::Float(FloatKind::F16);
    // The half columns the forward adds to an output column before scaling it down.
    for (rounding, shift) in [(NearestMode::Floor, 0), (NearestMode::Exact, 1)] {
        let filled = |width: usize, value: f32| {
            TestInput::builder(client.clone(), vec![1, 1, width, 1])
                .dtype(dtype)
                .custom(vec![value; width])
                .generate_without_host_data()
        };
        let gradient = filled(100, 0.0);
        interpolate_backward(
            &client,
            filled(100, 0.0).binding(),
            filled(150, 1.0).binding(),
            gradient.clone().binding(),
            InterpolateOptions {
                mode: InterpolateMode::Nearest(rounding),
                ..FLOOR
            },
            dtype,
        )
        .expect("an f16 nearest backward should launch");

        let gradient = HostData::from_tensor_handle(&client, gradient, HostDataType::F32);
        let gathered: Vec<_> = (0..100).map(|x| gradient.get_f32(&[0, 0, x, 0])).collect();
        let mut sampled = vec![0.0; 100];
        for column in 0..150 {
            sampled[(2 * column + shift) * 100 / (2 * 150)] += 1.0;
        }
        assert_eq!(gathered, sampled, "{rounding:?}");
    }
}
