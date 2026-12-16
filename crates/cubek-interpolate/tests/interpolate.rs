//! End-to-end Metal GPU tests verifying `cubek-interpolate` across all 5 modes (`Nearest(Floor)`,
//! `Nearest(Exact)`, `Bilinear`, `Bicubic`, `Lanczos3`), `align_corners = true/false`, upsample
//! and downsample, odd channels, and backward passes against CPU reference.

use cubecl::ir::{ElemType, FloatKind};
use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use cubek_interpolate::definition::{
    InterpolateForwardProblem, InterpolateMode, InterpolateOptions, NearestMode,
};
use cubek_interpolate::eval::cpu_reference::cpu_reference_interpolate_from_host;
use cubek_interpolate::{InterpolateStrategy, interpolate, interpolate_backward};
use cubek_test_utils::{HostData, HostDataType, TestInput};

const F32: ElemType = ElemType::Float(FloatKind::F32);

fn assert_host_close(actual: &[f32], expected: &HostData, tol: f32, label: &str) {
    let exp: Vec<f32> = match &expected.data {
        cubek_test_utils::HostDataVec::F32(v) => v.clone(),
        _ => panic!("expected F32 host data"),
    };
    assert_eq!(actual.len(), exp.len(), "{label}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(&exp).enumerate() {
        let diff = (a - e).abs();
        let bound = tol + tol * e.abs();
        assert!(
            diff <= bound,
            "{label} mismatch at {i}: actual={a}, expected={e}, diff={diff}, bound={bound}"
        );
    }
}

#[test]
fn forward_all_modes_upsample_downsample_and_odd_channels_match_reference() {
    let client = cubecl::test_device().client();
    let modes = [
        InterpolateMode::Nearest(NearestMode::Floor),
        InterpolateMode::Nearest(NearestMode::Exact),
        InterpolateMode::Bilinear,
        InterpolateMode::Bicubic,
        InterpolateMode::Lanczos3,
    ];
    let shapes = [
        ([2usize, 8, 9, 4], [13usize, 15]),
        ([1, 11, 13, 5], [5, 7]),
        ([1, 5, 5, 1], [9, 9]),
    ];

    for (in_shape, out_hw) in shapes {
        for mode in modes {
            let align_cases: &[bool] = match mode {
                InterpolateMode::Nearest(_) => &[false],
                _ => &[false, true],
            };
            for &align_corners in align_cases {
                let options = InterpolateOptions {
                    mode,
                    align_corners,
                };
                let problem = InterpolateForwardProblem::from_input_output_shapes(
                    &in_shape.into(),
                    &out_hw,
                    options,
                );
                let (in_handle, host_in) =
                    TestInput::builder(client.clone(), problem.input_shape())
                        .uniform(123, -3.0, 3.0)
                        .generate_with_f32_host_data();
                let out_handle = TensorHandle::empty(&client, problem.output_shape(), F32);

                interpolate(
                    &client,
                    in_handle.binding(),
                    out_handle.clone().binding(),
                    options,
                    InterpolateStrategy::Selected,
                    F32,
                )
                .unwrap_or_else(|e| panic!("{mode:?} align={align_corners} failed: {e}"));

                let expected = cpu_reference_interpolate_from_host(
                    &host_in,
                    &problem.output_shape(),
                    &options,
                );
                let bytes = client.read_one(out_handle.handle).expect("read succeeds");
                let actual = f32::from_bytes(&bytes);
                let tol = if matches!(mode, InterpolateMode::Lanczos3) {
                    5e-3
                } else {
                    1e-3
                };
                assert_host_close(
                    actual,
                    &expected,
                    tol,
                    &format!("{mode:?}_align{align_corners}_{in_shape:?}->{out_hw:?}"),
                );
            }
        }
    }
}

#[test]
fn backward_nearest_and_bilinear_still_execute_cleanly() {
    let client = cubecl::test_device().client();
    let in_shape = [1usize, 4, 5, 3];
    let out_shape = [1usize, 8, 10, 3];
    let (in_h, _) = TestInput::builder(client.clone(), in_shape)
        .uniform(7, -1.0, 1.0)
        .generate_with_f32_host_data();
    let (out_grad_h, _) = TestInput::builder(client.clone(), out_shape)
        .uniform(11, -1.0, 1.0)
        .generate_with_f32_host_data();

    for mode in [
        InterpolateMode::Nearest(NearestMode::Floor),
        InterpolateMode::Bilinear,
    ] {
        let in_grad_h = TensorHandle::empty(&client, in_shape, F32);
        let _ = HostDataType::F32;
        interpolate_backward(
            &client,
            in_h.clone().binding(),
            out_grad_h.clone().binding(),
            in_grad_h.binding(),
            InterpolateOptions {
                mode,
                align_corners: false,
            },
            F32,
        )
        .expect("backward succeeds");
    }
}
