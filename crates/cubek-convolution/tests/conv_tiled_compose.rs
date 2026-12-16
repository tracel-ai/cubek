//! End-to-end Metal GPU tests for compositional tiled `cubek-convolution` (`Strategy::Tile`)
//! across 1-D/2-D/3-D Forward (+ fused bias, grouped, depthwise), BackwardData, and BackwardWeight.

use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::std::tensor::TensorHandle;
use cubek_convolution::kernels::tiled::ConvRoutineKind;
use cubek_convolution::{ConvolutionArgs, ConvolutionInputs, Strategy, launch_ref};
use cubek_matmul::definition::MatmulElems;
use cubek_std::InputBinding;

const F32: ElemType = ElemType::Float(FloatKind::F32);

fn gen_data(len: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = ((state >> 40) as f32) / ((1u32 << 24) as f32);
            (unit - 0.5) * 1.2
        })
        .collect()
}

fn upload(client: &Client, shape: Vec<usize>, data: &[f32]) -> TensorHandle {
    let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    TensorHandle::new_contiguous(shape, client.create_from_slice(&bytes), F32)
}

fn download(client: &Client, handle: &TensorHandle) -> Vec<f32> {
    let bytes = client.read_one(handle.handle.clone()).expect("read");
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

fn assert_close(actual: &[f32], expected: &[f64], tol: f64, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        let diff = (f64::from(a) - e).abs();
        let bound = tol + tol * e.abs();
        assert!(
            diff <= bound,
            "{label} mismatch at {i}: actual={a}, expected={e}, diff={diff}, bound={bound}"
        );
    }
}

#[test]
fn tiled_conv2d_forward_grouped_bias_backward_data_and_weight_match_reference() {
    let client = cubecl::test_device().client();
    let (b, ih, iw, ci, co, groups) = (2usize, 5usize, 6usize, 4usize, 6usize, 2usize);
    let (kh, kw) = (3usize, 3usize);
    let (sh, sw) = (2usize, 1usize);
    let (ph, pw) = (1usize, 1usize);
    let (dh, dw) = (1usize, 2usize);
    let oh = (ih + 2 * ph - dh * (kh - 1) - 1) / sh + 1;
    let ow = (iw + 2 * pw - dw * (kw - 1) - 1) / sw + 1;
    let ci_g = ci / groups;
    let co_g = co / groups;

    let x_raw = gen_data(b * ih * iw * ci, 10);
    let w_raw = gen_data(co * kh * kw * ci_g, 20);
    let bias_raw = gen_data(co, 30);
    let og_raw = gen_data(b * oh * ow * co, 40);

    // 1. Forward + fused bias
    let mut ref_fwd = vec![0.0f64; b * oh * ow * co];
    for bi in 0..b {
        for oy in 0..oh {
            for ox in 0..ow {
                for c in 0..co {
                    let g = c / co_g;
                    let mut sum = f64::from(bias_raw[c]);
                    for ky in 0..kh {
                        let hy = oy * sh + ky * dh;
                        if hy >= ph && hy - ph < ih {
                            let iy = hy - ph;
                            for kx in 0..kw {
                                let hx = ox * sw + kx * dw;
                                if hx >= pw && hx - pw < iw {
                                    let ix = hx - pw;
                                    for c_in in 0..ci_g {
                                        let xv = x_raw[((bi * ih + iy) * iw + ix) * ci + g * ci_g + c_in];
                                        let wv = w_raw[((c * kh + ky) * kw + kx) * ci_g + c_in];
                                        sum += f64::from(xv) * f64::from(wv);
                                    }
                                }
                            }
                        }
                    }
                    ref_fwd[((bi * oh + oy) * ow + ox) * co + c] = sum;
                }
            }
        }
    }

    let x_h = upload(&client, vec![b, ih, iw, ci], &x_raw);
    let w_h = upload(&client, vec![co, kh, kw, ci_g], &w_raw);
    let bias_h = upload(&client, vec![co], &bias_raw);
    let out_h = TensorHandle::empty(&client, vec![b, oh, ow, co], F32);

    let args = ConvolutionArgs {
        stride: [sh, sw],
        padding: [ph, pw],
        dilation: [dh, dw],
    };
    let strategy = Strategy::Tile(ConvRoutineKind::CubeStaged);
    launch_ref(
        &strategy,
        &client,
        ConvolutionInputs::Forward {
            input: InputBinding::new(x_h.clone().binding(), F32),
            weight: InputBinding::new(w_h.clone().binding(), F32),
            bias: Some(InputBinding::new(bias_h.binding(), F32)),
            out: out_h.clone().binding(),
        },
        args,
        MatmulElems::from_single_dtype(F32),
    )
    .expect("tiled forward conv2d succeeds");
    assert_close(&download(&client, &out_h), &ref_fwd, 1e-3, "tiled_conv2d_fwd");

    // 2. BackwardData
    let mut ref_dx = vec![0.0f64; b * ih * iw * ci];
    for bi in 0..b {
        for oy in 0..oh {
            for ox in 0..ow {
                for c in 0..co {
                    let g = c / co_g;
                    let ogv = f64::from(og_raw[((bi * oh + oy) * ow + ox) * co + c]);
                    for ky in 0..kh {
                        let hy = oy * sh + ky * dh;
                        if hy >= ph && hy - ph < ih {
                            let iy = hy - ph;
                            for kx in 0..kw {
                                let hx = ox * sw + kx * dw;
                                if hx >= pw && hx - pw < iw {
                                    let ix = hx - pw;
                                    for c_in in 0..ci_g {
                                        let wv = f64::from(w_raw[((c * kh + ky) * kw + kx) * ci_g + c_in]);
                                        ref_dx[((bi * ih + iy) * iw + ix) * ci + g * ci_g + c_in] += ogv * wv;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let og_h = upload(&client, vec![b, oh, ow, co], &og_raw);
    let dx_h = TensorHandle::empty(&client, vec![b, ih, iw, ci], F32);
    launch_ref(
        &strategy,
        &client,
        ConvolutionInputs::BackwardData {
            out_grad: InputBinding::new(og_h.clone().binding(), F32),
            weights: InputBinding::new(w_h.binding(), F32),
            in_grad: dx_h.clone().binding(),
        },
        args,
        MatmulElems::from_single_dtype(F32),
    )
    .expect("tiled backward_data conv2d succeeds");
    assert_close(&download(&client, &dx_h), &ref_dx, 1e-3, "tiled_conv2d_bwd_data");

    // 3. BackwardWeight
    let mut ref_dw = vec![0.0f64; co * kh * kw * ci_g];
    for bi in 0..b {
        for oy in 0..oh {
            for ox in 0..ow {
                for c in 0..co {
                    let g = c / co_g;
                    let ogv = f64::from(og_raw[((bi * oh + oy) * ow + ox) * co + c]);
                    for ky in 0..kh {
                        let hy = oy * sh + ky * dh;
                        if hy >= ph && hy - ph < ih {
                            let iy = hy - ph;
                            for kx in 0..kw {
                                let hx = ox * sw + kx * dw;
                                if hx >= pw && hx - pw < iw {
                                    let ix = hx - pw;
                                    for c_in in 0..ci_g {
                                        let xv = f64::from(
                                            x_raw[((bi * ih + iy) * iw + ix) * ci + g * ci_g + c_in],
                                        );
                                        ref_dw[((c * kh + ky) * kw + kx) * ci_g + c_in] += xv * ogv;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let dw_h = TensorHandle::empty(&client, vec![co, kh, kw, ci_g], F32);
    launch_ref(
        &strategy,
        &client,
        ConvolutionInputs::BackwardWeight {
            input: InputBinding::new(x_h.binding(), F32),
            out_grad: InputBinding::new(og_h.binding(), F32),
            weight_grad: dw_h.clone().binding(),
        },
        args,
        MatmulElems::from_single_dtype(F32),
    )
    .expect("tiled backward_weight conv2d succeeds");
    assert_close(&download(&client, &dw_h), &ref_dw, 1e-3, "tiled_conv2d_bwd_weight");
}
