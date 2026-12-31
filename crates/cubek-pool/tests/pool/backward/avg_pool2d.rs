use super::make_problem;
use crate::pool::{PoolBackward, Seeded, Unpooled};
use crate::pool::{build_output_tensor, output_host_f32, validate_test};
use cubecl::{
    ir::{ElemType, FloatKind},
    zspace::Shape,
};
use cubek_pool::{
    definition::AvgPoolOptions, eval::cpu_reference::cpu_reference_pool_backward, pool2d_backward,
};
use cubek_test_utils::ScopeChecker;
use cubek_test_utils::{TestInput, assert_equals_approx};

const AVG_POOL2D_BACKWARD_TOLERANCE: f32 = 0.000001;

#[test]
fn test_avg_pool2d_backward() {
    let problem = make_problem(
        [4, 4],
        Shape::from([2, 4, 4, 2]),
        false,
        AvgPoolOptions::new([3, 3], [1, 1], [1, 1], false, false),
    );
    PoolBackward.check([Unpooled {
        problem,
        input: Seeded {
            seed: 5678,
            inputs: -10.0..10.0,
        },
        tolerance: AVG_POOL2D_BACKWARD_TOLERANCE,
    }]);
}

#[test]
fn test_avg_pool2d_backward_strided_no_pad() {
    let problem = make_problem(
        [6, 6],
        Shape::from([2, 3, 3, 4]),
        false,
        AvgPoolOptions::new([2, 2], [2, 2], [0, 0], false, false),
    );
    PoolBackward.check([Unpooled {
        problem,
        input: Seeded {
            seed: 1234,
            inputs: -1.0..1.0,
        },
        tolerance: AVG_POOL2D_BACKWARD_TOLERANCE,
    }]);
}

#[test]
fn test_avg_pool2d_backward_exclude_pad() {
    let problem = make_problem(
        [5, 5],
        Shape::from([1, 3, 3, 1]),
        false,
        AvgPoolOptions::new([3, 3], [2, 2], [1, 1], false, false),
    );
    PoolBackward.check([Unpooled {
        problem,
        input: Seeded {
            seed: 9999,
            inputs: -1.0..1.0,
        },
        tolerance: AVG_POOL2D_BACKWARD_TOLERANCE,
    }]);
}

#[test]
fn test_avg_pool2d_backward_non_square_asymmetric() {
    let problem = make_problem(
        [5, 7],
        Shape::from([2, 6, 3, 3]),
        false,
        AvgPoolOptions::new([2, 3], [1, 2], [1, 0], false, true),
    );
    PoolBackward.check([Unpooled {
        problem,
        input: Seeded {
            seed: 3456,
            inputs: -1.0..1.0,
        },
        tolerance: AVG_POOL2D_BACKWARD_TOLERANCE,
    }]);
}

#[test]
fn test_avg_pool2d_backward_ceil_mode() {
    let client = cubecl::test_device().client();
    for count_include_pad in [true, false] {
        for (input_size, out_size, kernel, padding, upstream, expected) in [
            (
                [1, 5],
                [1, 3],
                [1, 2],
                [0, 0],
                vec![2.0, 4.0, 8.0],
                vec![1.0, 1.0, 2.0, 2.0, 8.0],
            ),
            // Padded counts: [9, 6, 6, 4]; valid counts: [4, 2, 2, 1].
            (
                [3, 3],
                [2, 2],
                [3, 3],
                [1, 1],
                vec![36.0, 24.0, 24.0, 16.0],
                if count_include_pad {
                    vec![4.0; 9]
                } else {
                    vec![9.0, 9.0, 12.0, 9.0, 9.0, 12.0, 12.0, 12.0, 16.0]
                },
            ),
        ] {
            let shape = [1, input_size[0], input_size[1], 1];
            let out_shape = Shape::from([1, out_size[0], out_size[1], 1]);
            let problem = make_problem(
                input_size,
                out_shape.clone(),
                false,
                AvgPoolOptions::new(kernel, kernel, padding, true, count_include_pad),
            );
            let (input, input_data) = TestInput::builder(client.clone(), shape)
                .zeros()
                .generate_with_f32_host_data();
            let (grad, grad_data) = TestInput::builder(client.clone(), out_shape)
                .custom(upstream)
                .generate_with_f32_host_data();
            let expected = TestInput::builder(client.clone(), shape)
                .custom(expected)
                .f32_host_data();
            let output = build_output_tensor(&client, shape.to_vec(), input.dtype);
            let launched = pool2d_backward(
                &client,
                input.clone().binding(),
                grad.binding(),
                output.clone().binding(),
                problem.mode.clone(),
                input.dtype,
            );
            validate_test(
                &problem,
                launched,
                output_host_f32(&client, output),
                expected.clone(),
                AVG_POOL2D_BACKWARD_TOLERANCE,
            );
            assert_equals_approx(
                &cpu_reference_pool_backward(&grad_data, &input_data, problem),
                &expected,
                AVG_POOL2D_BACKWARD_TOLERANCE,
            )
            .as_test_outcome()
            .enforce();
        }
    }
}

#[test]
fn test_avg_pool2d_backward_dilation_include_pad_ceil_mode() {
    run_dilated_ceil_case(true);
}

#[test]
fn test_avg_pool2d_backward_dilation_exclude_pad_ceil_mode() {
    run_dilated_ceil_case(false);
}

fn run_dilated_ceil_case(count_include_pad: bool) {
    // Height windows are disjoint; width windows overlap and only sample odd columns.
    // Ceil mode also leaves taps beyond the explicit end padding on both axes.
    let problem = make_problem(
        [10, 6],
        Shape::from([2, 3, 3, 4]),
        false,
        AvgPoolOptions::new([2, 3], [5, 2], [1, 1], true, count_include_pad).with_dilation([3, 2]),
    );
    PoolBackward.check([Unpooled {
        problem,
        input: Seeded {
            seed: 2468,
            inputs: -10.0..10.0,
        },
        tolerance: AVG_POOL2D_BACKWARD_TOLERANCE,
    }]);
}

/// Center pixel (63, 63) is covered by all 64x64 = 4096 windows. With upstream gradient 4096.0
/// and window area 4096, each window contributes 1.0; an f16 accumulator saturates at 2048.
#[test]
fn test_avg_pool2d_backward_f16_large_window_accumulates_in_f32() {
    let client = cubecl::test_device().client();
    let dtype = ElemType::Float(FloatKind::F16);
    let input_shape = vec![1, 127, 127, 1];
    let out_grad_shape = vec![1, 64, 64, 1];

    for count_include_pad in [true, false] {
        let input = build_output_tensor(&client, input_shape.clone(), dtype);
        let out_grad = TestInput::builder(client.clone(), out_grad_shape.clone())
            .dtype(dtype)
            .custom(vec![4096.0; out_grad_shape.iter().product()])
            .generate_without_host_data();
        let in_grad = build_output_tensor(&client, input_shape.clone(), dtype);

        pool2d_backward(
            &client,
            input.binding(),
            out_grad.binding(),
            in_grad.clone().binding(),
            AvgPoolOptions::new([64, 64], [1, 1], [0, 0], false, count_include_pad).into(),
            dtype,
        )
        .expect("f16 avg pool 2d backward should launch");

        let actual = output_host_f32(&client, in_grad).get_f32(&[0, 63, 63, 0]);
        assert!(
            (actual - 4096.0).abs() <= 1.0,
            "count_include_pad={count_include_pad}: expected 4096, got {actual}"
        );
    }
}
