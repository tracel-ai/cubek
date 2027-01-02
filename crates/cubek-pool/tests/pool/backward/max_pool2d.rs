use super::make_problem;
use crate::pool::{PoolBackward, Seeded, Unpooled};
use crate::pool::{build_output_tensor, output_host_f32};
use cubecl::{
    ir::{ElemType, FloatKind, IntKind},
    zspace::Shape,
};
use cubek_pool::{definition::MaxPoolOptions, pool2d_with_indices_backward};
use cubek_test_utils::{ScopeChecker, TestInput};

const MAX_POOL2D_BACKWARD_TOLERANCE: f32 = 0.0;

#[test]
fn test_max_pool2d_backward() {
    let options = MaxPoolOptions::new([3, 3], [1, 1], [1, 1], [1, 1], false);
    let problem = make_problem([4, 4], Shape::from([2, 4, 4, 2]), true, options);
    PoolBackward.check([Unpooled {
        problem,
        input: Seeded {
            seed: 5678,
            inputs: -10.0..10.0,
        },
        tolerance: MAX_POOL2D_BACKWARD_TOLERANCE,
    }]);
}

#[test]
fn test_max_pool2d_backward_strided_no_pad() {
    let options = MaxPoolOptions::new([2, 2], [2, 2], [0, 0], [1, 1], false);
    let problem = make_problem([6, 6], Shape::from([2, 3, 3, 4]), true, options);
    PoolBackward.check([Unpooled {
        problem,
        input: Seeded {
            seed: 1234,
            inputs: -1.0..1.0,
        },
        tolerance: MAX_POOL2D_BACKWARD_TOLERANCE,
    }]);
}

#[test]
fn test_max_pool2d_backward_dilated() {
    let options = MaxPoolOptions::new([3, 3], [1, 1], [0, 0], [2, 2], false);
    let problem = make_problem([8, 8], Shape::from([1, 4, 4, 3]), true, options);
    PoolBackward.check([Unpooled {
        problem,
        input: Seeded {
            seed: 2345,
            inputs: -1.0..1.0,
        },
        tolerance: MAX_POOL2D_BACKWARD_TOLERANCE,
    }]);
}

#[test]
fn test_max_pool2d_backward_non_square_asymmetric() {
    let options = MaxPoolOptions::new([2, 3], [1, 2], [1, 0], [1, 1], false);
    let problem = make_problem([5, 7], Shape::from([2, 6, 3, 3]), true, options);
    PoolBackward.check([Unpooled {
        problem,
        input: Seeded {
            seed: 3456,
            inputs: -1.0..1.0,
        },
        tolerance: MAX_POOL2D_BACKWARD_TOLERANCE,
    }]);
}

#[test]
fn test_max_pool2d_backward_ceil_mode() {
    let options = MaxPoolOptions::new([2, 2], [2, 2], [0, 0], [1, 1], true);
    let problem = make_problem([5, 5], Shape::from([2, 3, 3, 4]), true, options);
    PoolBackward.check([Unpooled {
        problem,
        input: Seeded {
            seed: 4567,
            inputs: -1.0..1.0,
        },
        tolerance: MAX_POOL2D_BACKWARD_TOLERANCE,
    }]);
}

/// Center pixel (63, 63) is the argmax of all 64x64 = 4096 windows. Each window routes a 1.0
/// gradient to it; an f16 accumulator saturates at 2048.
#[test]
fn test_max_pool2d_backward_f16_large_window_accumulates_in_f32() {
    let client = cubecl::test_device().client();
    let dtype = ElemType::Float(FloatKind::F16);
    let indices_dtype = ElemType::Int(IntKind::I32);
    let input_shape = vec![1, 127, 127, 1];
    let out_grad_shape = vec![1, 64, 64, 1];
    let center_index = (63 * 127 + 63) as f32;

    let input = build_output_tensor(&client, input_shape.clone(), dtype);
    let out_grad = TestInput::builder(client.clone(), out_grad_shape.clone())
        .dtype(dtype)
        .custom(vec![1.0; out_grad_shape.iter().product()])
        .generate_without_host_data();
    let indices = TestInput::builder(client.clone(), out_grad_shape.clone())
        .dtype(indices_dtype)
        .custom(vec![center_index; out_grad_shape.iter().product()])
        .generate_without_host_data();
    let in_grad = build_output_tensor(&client, input_shape, dtype);

    pool2d_with_indices_backward(
        &client,
        input.binding(),
        out_grad.binding(),
        indices.binding(),
        in_grad.clone().binding(),
        MaxPoolOptions::new([64, 64], [1, 1], [0, 0], [1, 1], false).into(),
        dtype,
        indices_dtype,
    )
    .expect("f16 max pool 2d backward should launch");

    let actual = output_host_f32(&client, in_grad).get_f32(&[0, 63, 63, 0]);
    assert!(
        (actual - 4096.0).abs() <= 1.0,
        "expected 4096, got {actual}"
    );
}
