use core::f64::consts::PI;

use cubecl::tile::{Dimension, Partitioning};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_std::operand::FftLayout;

use crate::fft::FftUnitStage;
use crate::fft::base::{read_axis_checked, window_base_offset, write_axis_checked};

/// Executes a unit-scope elementwise FFT stage across every unit coordinate in `partitioning`.
#[cube]
#[allow(
    clippy::too_many_arguments,
    reason = "device unit FFT microkernel takes input/output tensors, runtime dimension scalars, and comptime stage flags"
)]
pub(crate) fn unit_fft_microkernel<F: Float>(
    partitioning: &Partitioning,
    in0: &Tensor<F>,
    in1: &ComptimeOption<&Tensor<F>>,
    out0: &mut Tensor<F>,
    out1: ComptimeOption<&mut Tensor<F>>,
    total: u32,
    param0: u32,
    param1: u32,
    scale: f32,
    #[comptime] stage: FftUnitStage,
    #[comptime] layout: FftLayout,
    #[comptime] work_dim: Dimension,
    #[comptime] items_per_unit: usize,
    #[comptime] axis_dim: usize,
    #[comptime] rank: usize,
) {
    let total_usize = total as usize;
    let p0 = param0 as usize;
    let p1 = param1 as usize;
    let scale_f = F::cast_from(scale);

    #[comptime]
    match out1 {
        ComptimeOption::Some(out1_ref) => {
            for unit in partitioning {
                let base = unit.origin(work_dim);
                if comptime!(items_per_unit == 1) {
                    if base < total_usize {
                        run_unit_item_two_out::<F>(
                            base, in0, in1, out0, out1_ref, p0, p1, scale_f, stage, layout,
                            axis_dim, rank,
                        );
                    }
                } else {
                    for step in 0..items_per_unit {
                        let work_idx = base + step;
                        if work_idx < total_usize {
                            run_unit_item_two_out::<F>(
                                work_idx, in0, in1, out0, out1_ref, p0, p1, scale_f, stage, layout,
                                axis_dim, rank,
                            );
                        }
                    }
                }
            }
        }
        ComptimeOption::None => {
            for unit in partitioning {
                let base = unit.origin(work_dim);
                if comptime!(items_per_unit == 1) {
                    if base < total_usize {
                        run_unit_item_one_out::<F>(
                            base, in0, in1, out0, p0, p1, scale_f, stage, axis_dim, rank,
                        );
                    }
                } else {
                    for step in 0..items_per_unit {
                        let work_idx = base + step;
                        if work_idx < total_usize {
                            run_unit_item_one_out::<F>(
                                work_idx, in0, in1, out0, p0, p1, scale_f, stage, axis_dim, rank,
                            );
                        }
                    }
                }
            }
        }
    }
}

#[cube]
#[allow(
    clippy::too_many_arguments,
    clippy::clone_on_copy,
    reason = "handles planar FourStepTranspose, RealPack, planar RealPost, and planar/interleaved RealPre"
)]
fn run_unit_item_two_out<F: Float>(
    pos: usize,
    in0: &Tensor<F>,
    in1: &ComptimeOption<&Tensor<F>>,
    out0: &mut Tensor<F>,
    out1: &mut Tensor<F>,
    param0: usize,
    param1: usize,
    scale_f: F,
    #[comptime] stage: FftUnitStage,
    #[comptime] layout: FftLayout,
    #[comptime] axis_dim: usize,
    #[comptime] rank: usize,
) {
    match comptime!(stage) {
        FftUnitStage::FourStepTranspose => {
            let n1 = param0;
            let n2 = param1;
            let n_fft = n1 * n2;
            let inner = pos % n_fft;
            let window = pos / n_fft;
            let k2 = inner / n1;
            let k1 = inner - k2 * n1;
            let src = k1 * n2 + k2;

            let in1_ref = in1.clone().unwrap();
            let in0_base = window_base_offset(in0, window, axis_dim, rank);
            let in1_base = window_base_offset(in1_ref, window, axis_dim, rank);
            let out0_base = window_base_offset(&*out0, window, axis_dim, rank);
            let out0_stride = out0.stride(axis_dim);
            let out0_limit = out0.shape(axis_dim);
            let out1_base = window_base_offset(&*out1, window, axis_dim, rank);
            let out1_stride = out1.stride(axis_dim);
            let out1_limit = out1.shape(axis_dim);

            let re = read_axis_checked(
                in0,
                in0_base,
                in0.stride(axis_dim),
                in0.shape(axis_dim),
                src,
                0usize,
            ) * scale_f;
            let im = read_axis_checked(
                in1_ref,
                in1_base,
                in1_ref.stride(axis_dim),
                in1_ref.shape(axis_dim),
                src,
                0usize,
            ) * scale_f;
            write_axis_checked(out0, out0_base, out0_stride, out0_limit, inner, re, 0usize);
            write_axis_checked(out1, out1_base, out1_stride, out1_limit, inner, im, 0usize);
        }
        FftUnitStage::RealPack => {
            let m = param0;
            let signal_len = param1;
            let k = pos % m;
            let window = pos / m;
            let in0_base = window_base_offset(in0, window, axis_dim, rank);
            let in0_stride = in0.stride(axis_dim);
            let in0_limit = in0.shape(axis_dim);
            let out0_base = window_base_offset(&*out0, window, axis_dim, rank);
            let out0_stride = out0.stride(axis_dim);
            let out0_limit = out0.shape(axis_dim);
            let out1_base = window_base_offset(&*out1, window, axis_dim, rank);
            let out1_stride = out1.stride(axis_dim);
            let out1_limit = out1.shape(axis_dim);

            let even = 2 * k;
            let odd = even + 1;
            let even_val = if even < signal_len {
                read_axis_checked(in0, in0_base, in0_stride, in0_limit, even, 0usize)
            } else {
                F::new(0.0)
            };
            let odd_val = if odd < signal_len {
                read_axis_checked(in0, in0_base, in0_stride, in0_limit, odd, 0usize)
            } else {
                F::new(0.0)
            };
            write_axis_checked(
                out0,
                out0_base,
                out0_stride,
                out0_limit,
                k,
                even_val,
                0usize,
            );
            write_axis_checked(out1, out1_base, out1_stride, out1_limit, k, odd_val, 0usize);
        }
        FftUnitStage::RealPost => {
            let m = param0;
            let n_fft = 2 * m;
            let n_freq = m + 1;
            let k = pos % n_freq;
            let window = pos / n_freq;
            let in1_ref = in1.clone().unwrap();
            let (x_re, x_im) =
                compute_real_post::<F>(in0, in1_ref, window, k, m, n_fft, axis_dim, rank);
            let out0_base = window_base_offset(&*out0, window, axis_dim, rank);
            let out0_stride = out0.stride(axis_dim);
            let out0_limit = out0.shape(axis_dim);
            let out1_base = window_base_offset(&*out1, window, axis_dim, rank);
            let out1_stride = out1.stride(axis_dim);
            let out1_limit = out1.shape(axis_dim);
            write_axis_checked(
                out0,
                out0_base,
                out0_stride,
                out0_limit,
                k,
                x_re * scale_f,
                0usize,
            );
            write_axis_checked(
                out1,
                out1_base,
                out1_stride,
                out1_limit,
                k,
                x_im * scale_f,
                0usize,
            );
        }
        FftUnitStage::RealPre => {
            let m = param0;
            let spec_bins = param1;
            let n_fft = 2 * m;
            let k = pos % m;
            let window = pos / m;
            let (y_re, y_im) = compute_real_pre::<F>(
                in0, in1, window, k, m, n_fft, spec_bins, layout, axis_dim, rank,
            );
            let out0_base = window_base_offset(&*out0, window, axis_dim, rank);
            let out0_stride = out0.stride(axis_dim);
            let out0_limit = out0.shape(axis_dim);
            let out1_base = window_base_offset(&*out1, window, axis_dim, rank);
            let out1_stride = out1.stride(axis_dim);
            let out1_limit = out1.shape(axis_dim);
            write_axis_checked(out0, out0_base, out0_stride, out0_limit, k, y_re, 0usize);
            write_axis_checked(out1, out1_base, out1_stride, out1_limit, k, y_im, 0usize);
        }
        FftUnitStage::RealUnpack => {}
    }
}

#[cube]
#[allow(
    clippy::too_many_arguments,
    clippy::clone_on_copy,
    reason = "handles interleaved FourStepTranspose, interleaved RealPost, and RealUnpack"
)]
fn run_unit_item_one_out<F: Float>(
    pos: usize,
    in0: &Tensor<F>,
    in1: &ComptimeOption<&Tensor<F>>,
    out0: &mut Tensor<F>,
    param0: usize,
    param1: usize,
    scale_f: F,
    #[comptime] stage: FftUnitStage,
    #[comptime] axis_dim: usize,
    #[comptime] rank: usize,
) {
    let in1_ref = in1.clone().unwrap();
    match comptime!(stage) {
        FftUnitStage::FourStepTranspose => {
            let n1 = param0;
            let n2 = param1;
            let n_fft = n1 * n2;
            let inner = pos % n_fft;
            let window = pos / n_fft;
            let k2 = inner / n1;
            let k1 = inner - k2 * n1;
            let src = k1 * n2 + k2;

            let in0_base = window_base_offset(in0, window, axis_dim, rank);
            let in1_base = window_base_offset(in1_ref, window, axis_dim, rank);
            let out0_base = window_base_offset(&*out0, window, axis_dim, rank);
            let out0_stride = out0.stride(axis_dim);
            let out0_limit = out0.shape(axis_dim);

            let re = read_axis_checked(
                in0,
                in0_base,
                in0.stride(axis_dim),
                in0.shape(axis_dim),
                src,
                0usize,
            ) * scale_f;
            let im = read_axis_checked(
                in1_ref,
                in1_base,
                in1_ref.stride(axis_dim),
                in1_ref.shape(axis_dim),
                src,
                0usize,
            ) * scale_f;
            write_axis_checked(out0, out0_base, out0_stride, out0_limit, inner, re, 0usize);
            write_axis_checked(out0, out0_base, out0_stride, out0_limit, inner, im, 1usize);
        }
        FftUnitStage::RealPost => {
            let m = param0;
            let n_fft = 2 * m;
            let n_freq = m + 1;
            let k = pos % n_freq;
            let window = pos / n_freq;
            let (x_re, x_im) =
                compute_real_post::<F>(in0, in1_ref, window, k, m, n_fft, axis_dim, rank);
            let out0_base = window_base_offset(&*out0, window, axis_dim, rank);
            let out0_stride = out0.stride(axis_dim);
            let out0_limit = out0.shape(axis_dim);
            write_axis_checked(
                out0,
                out0_base,
                out0_stride,
                out0_limit,
                k,
                x_re * scale_f,
                0usize,
            );
            write_axis_checked(
                out0,
                out0_base,
                out0_stride,
                out0_limit,
                k,
                x_im * scale_f,
                1usize,
            );
        }
        FftUnitStage::RealUnpack => {
            let m = param0;
            let k = pos % m;
            let window = pos / m;
            let in0_base = window_base_offset(in0, window, axis_dim, rank);
            let in1_base = window_base_offset(in1_ref, window, axis_dim, rank);
            let out0_base = window_base_offset(&*out0, window, axis_dim, rank);
            let out0_stride = out0.stride(axis_dim);
            let out0_limit = out0.shape(axis_dim);

            let re = read_axis_checked(
                in0,
                in0_base,
                in0.stride(axis_dim),
                in0.shape(axis_dim),
                k,
                0usize,
            ) * scale_f;
            let im = read_axis_checked(
                in1_ref,
                in1_base,
                in1_ref.stride(axis_dim),
                in1_ref.shape(axis_dim),
                k,
                0usize,
            ) * scale_f;
            write_axis_checked(out0, out0_base, out0_stride, out0_limit, 2 * k, re, 0usize);
            write_axis_checked(
                out0,
                out0_base,
                out0_stride,
                out0_limit,
                2 * k + 1,
                im,
                0usize,
            );
        }
        FftUnitStage::RealPack | FftUnitStage::RealPre => {}
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn compute_real_post<F: Float>(
    packed_re: &Tensor<F>,
    packed_im: &Tensor<F>,
    window: usize,
    k: usize,
    m: usize,
    n_fft: usize,
    #[comptime] axis_dim: usize,
    #[comptime] rank: usize,
) -> (F, F) {
    let re_base = window_base_offset(packed_re, window, axis_dim, rank);
    let re_stride = packed_re.stride(axis_dim);
    let re_limit = packed_re.shape(axis_dim);
    let im_base = window_base_offset(packed_im, window, axis_dim, rank);
    let im_stride = packed_im.stride(axis_dim);
    let im_limit = packed_im.shape(axis_dim);

    if k == 0 {
        let y0_re = read_axis_checked(packed_re, re_base, re_stride, re_limit, 0usize, 0usize);
        let y0_im = read_axis_checked(packed_im, im_base, im_stride, im_limit, 0usize, 0usize);
        (y0_re + y0_im, F::new(0.0))
    } else if k == m {
        let y0_re = read_axis_checked(packed_re, re_base, re_stride, re_limit, 0usize, 0usize);
        let y0_im = read_axis_checked(packed_im, im_base, im_stride, im_limit, 0usize, 0usize);
        (y0_re - y0_im, F::new(0.0))
    } else {
        let a_re = read_axis_checked(packed_re, re_base, re_stride, re_limit, k, 0usize);
        let a_im = read_axis_checked(packed_im, im_base, im_stride, im_limit, k, 0usize);
        let b_re = read_axis_checked(packed_re, re_base, re_stride, re_limit, m - k, 0usize);
        let b_im = -read_axis_checked(packed_im, im_base, im_stride, im_limit, m - k, 0usize);

        let theta = -F::new(2.0 * PI) * F::cast_from(k) / F::cast_from(n_fft);
        let c = theta.cos();
        let s = theta.sin();
        let one_plus_s = F::new(1.0) + s;
        let one_minus_s = F::new(1.0) - s;
        let x_re = F::new(0.5) * (a_re * one_plus_s + a_im * c + b_re * one_minus_s - b_im * c);
        let x_im = F::new(0.5) * (a_im * one_plus_s - a_re * c + b_re * c + b_im * one_minus_s);
        (x_re, x_im)
    }
}

#[cube]
#[allow(clippy::too_many_arguments, clippy::clone_on_copy)]
fn compute_real_pre<F: Float>(
    in0: &Tensor<F>,
    in1: &ComptimeOption<&Tensor<F>>,
    window: usize,
    k: usize,
    m: usize,
    n_fft: usize,
    spec_bins: usize,
    #[comptime] layout: FftLayout,
    #[comptime] axis_dim: usize,
    #[comptime] rank: usize,
) -> (F, F) {
    let in0_base = window_base_offset(in0, window, axis_dim, rank);
    let in0_stride = in0.stride(axis_dim);
    let in0_limit = in0.shape(axis_dim);

    if k == 0 {
        let x0_re = read_axis_checked(in0, in0_base, in0_stride, in0_limit, 0usize, 0usize);
        let xm_re = if m < spec_bins {
            read_axis_checked(in0, in0_base, in0_stride, in0_limit, m, 0usize)
        } else {
            F::new(0.0)
        };
        (F::new(0.5) * (x0_re + xm_re), F::new(0.5) * (x0_re - xm_re))
    } else {
        let mirror = m - k;
        let (x_re, x_im, xm_re, xm_im) = match comptime!(layout) {
            FftLayout::Planar => {
                let in1_ref = in1.clone().unwrap();
                let in1_base = window_base_offset(in1_ref, window, axis_dim, rank);
                let in1_stride = in1_ref.stride(axis_dim);
                let in1_limit = in1_ref.shape(axis_dim);
                let xr = if k < spec_bins {
                    read_axis_checked(in0, in0_base, in0_stride, in0_limit, k, 0usize)
                } else {
                    F::new(0.0)
                };
                let xi = if k < spec_bins {
                    read_axis_checked(in1_ref, in1_base, in1_stride, in1_limit, k, 0usize)
                } else {
                    F::new(0.0)
                };
                let xmr = if mirror < spec_bins {
                    read_axis_checked(in0, in0_base, in0_stride, in0_limit, mirror, 0usize)
                } else {
                    F::new(0.0)
                };
                let xmi = if mirror < spec_bins {
                    -read_axis_checked(in1_ref, in1_base, in1_stride, in1_limit, mirror, 0usize)
                } else {
                    F::new(0.0)
                };
                (xr, xi, xmr, xmi)
            }
            FftLayout::Interleaved => {
                let xr = if k < spec_bins {
                    read_axis_checked(in0, in0_base, in0_stride, in0_limit, k, 0usize)
                } else {
                    F::new(0.0)
                };
                let xi = if k < spec_bins {
                    read_axis_checked(in0, in0_base, in0_stride, in0_limit, k, 1usize)
                } else {
                    F::new(0.0)
                };
                let xmr = if mirror < spec_bins {
                    read_axis_checked(in0, in0_base, in0_stride, in0_limit, mirror, 0usize)
                } else {
                    F::new(0.0)
                };
                let xmi = if mirror < spec_bins {
                    -read_axis_checked(in0, in0_base, in0_stride, in0_limit, mirror, 1usize)
                } else {
                    F::new(0.0)
                };
                (xr, xi, xmr, xmi)
            }
        };

        let theta = F::new(2.0 * PI) * F::cast_from(k) / F::cast_from(n_fft);
        let c = theta.cos();
        let s = theta.sin();
        let one_plus_s = F::new(1.0) + s;
        let one_minus_s = F::new(1.0) - s;
        let y_re = F::new(0.5) * (x_re * one_minus_s - x_im * c + xm_re * one_plus_s + xm_im * c);
        let y_im = F::new(0.5) * (x_im * one_minus_s + x_re * c - xm_re * c + xm_im * one_plus_s);
        (y_re, y_im)
    }
}
