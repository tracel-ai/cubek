use core::f64::consts::PI;

use cubecl::tile::{Dimension, Partitioning};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_std::operand::FftLayout;

use crate::fft::FftUnitStage;
use crate::fft::base::{read_axis_checked, window_base_offset, write_axis_checked};

/// Executes a unit-scope elementwise FFT stage across every unit coordinate in `partitioning`.
#[cube]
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
                #[unroll(items_per_unit == 1)]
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
        ComptimeOption::None => {
            for unit in partitioning {
                let base = unit.origin(work_dim);
                #[unroll(items_per_unit == 1)]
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

#[cube]
fn read_window_axis<F: Float>(
    tensor: &Tensor<F>,
    window: usize,
    idx: usize,
    #[comptime] axis_dim: usize,
    #[comptime] rank: usize,
) -> F {
    let base = window_base_offset(tensor, window, axis_dim, rank);
    read_axis_checked(
        tensor,
        base,
        tensor.stride(axis_dim),
        tensor.shape(axis_dim),
        idx,
        0usize,
    )
}

#[cube]
fn write_window_axis<F: Float>(
    tensor: &mut Tensor<F>,
    window: usize,
    idx: usize,
    value: F,
    #[comptime] axis_dim: usize,
    #[comptime] rank: usize,
) {
    let base = window_base_offset(&*tensor, window, axis_dim, rank);
    let stride = tensor.stride(axis_dim);
    let limit = tensor.shape(axis_dim);
    write_axis_checked(tensor, base, stride, limit, idx, value, 0usize);
}

#[cube]
fn read_scaled_planar<F: Float>(
    in0: &Tensor<F>,
    in1: &Tensor<F>,
    window: usize,
    idx: usize,
    scale_f: F,
    #[comptime] axis_dim: usize,
    #[comptime] rank: usize,
) -> (F, F) {
    (
        read_window_axis(in0, window, idx, axis_dim, rank) * scale_f,
        read_window_axis(in1, window, idx, axis_dim, rank) * scale_f,
    )
}

#[cube]
fn write_planar_pair<F: Float>(
    out0: &mut Tensor<F>,
    out1: &mut Tensor<F>,
    window: usize,
    idx: usize,
    re: F,
    im: F,
    #[comptime] axis_dim: usize,
    #[comptime] rank: usize,
) {
    write_window_axis(out0, window, idx, re, axis_dim, rank);
    write_window_axis(out1, window, idx, im, axis_dim, rank);
}

#[cube]
fn write_interleaved_pair<F: Float>(
    out0: &mut Tensor<F>,
    window: usize,
    idx: usize,
    re: F,
    im: F,
    #[comptime] axis_dim: usize,
    #[comptime] rank: usize,
) {
    let out0_base = window_base_offset(&*out0, window, axis_dim, rank);
    let out0_stride = out0.stride(axis_dim);
    let out0_limit = out0.shape(axis_dim);
    write_axis_checked(out0, out0_base, out0_stride, out0_limit, idx, re, 0usize);
    write_axis_checked(out0, out0_base, out0_stride, out0_limit, idx, im, 1usize);
}

#[cube]
fn transpose_coords(pos: usize, n1: usize, n2: usize) -> (usize, usize, usize) {
    let n_fft = n1 * n2;
    let inner = pos % n_fft;
    let window = pos / n_fft;
    let k2 = inner / n1;
    let k1 = inner - k2 * n1;
    (window, inner, k1 * n2 + k2)
}

#[cube]
#[allow(
    clippy::clone_on_copy,
    reason = "the cube macro expands no dereference of a comptime option, only its clone"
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
    match stage {
        FftUnitStage::FourStepTranspose => {
            let (window, inner, src) = transpose_coords(pos, param0, param1);
            let (re, im) = read_scaled_planar::<F>(
                in0,
                in1.clone().unwrap(),
                window,
                src,
                scale_f,
                axis_dim,
                rank,
            );
            write_planar_pair::<F>(out0, out1, window, inner, re, im, axis_dim, rank);
        }
        FftUnitStage::RealPack => {
            let m = param0;
            let k = pos % m;
            let window = pos / m;
            let in0_base = window_base_offset(in0, window, axis_dim, rank);
            let in0_stride = in0.stride(axis_dim);
            let in0_limit = in0.shape(axis_dim).min(param1);
            let even = 2 * k;
            let even_val = read_axis_checked(in0, in0_base, in0_stride, in0_limit, even, 0usize);
            let odd_val = read_axis_checked(in0, in0_base, in0_stride, in0_limit, even + 1, 0usize);
            write_planar_pair::<F>(out0, out1, window, k, even_val, odd_val, axis_dim, rank);
        }
        FftUnitStage::RealPost => {
            let m = param0;
            let n_freq = m + 1;
            let k = pos % n_freq;
            let window = pos / n_freq;
            let (x_re, x_im) = compute_real_post::<F>(
                in0,
                in1.clone().unwrap(),
                window,
                k,
                m,
                2 * m,
                axis_dim,
                rank,
            );
            write_planar_pair::<F>(
                out0,
                out1,
                window,
                k,
                x_re * scale_f,
                x_im * scale_f,
                axis_dim,
                rank,
            );
        }
        FftUnitStage::RealPre => {
            let m = param0;
            let k = pos % m;
            let window = pos / m;
            let (y_re, y_im) = compute_real_pre::<F>(
                in0,
                in1,
                window,
                k,
                m,
                2 * m,
                param1,
                layout,
                axis_dim,
                rank,
            );
            write_planar_pair::<F>(out0, out1, window, k, y_re, y_im, axis_dim, rank);
        }
        FftUnitStage::RealUnpack => {}
    }
}

#[cube]
#[allow(
    clippy::clone_on_copy,
    reason = "the cube macro expands no dereference of a comptime option, only its clone"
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
    match stage {
        FftUnitStage::FourStepTranspose => {
            let (window, inner, src) = transpose_coords(pos, param0, param1);
            let (re, im) =
                read_scaled_planar::<F>(in0, in1_ref, window, src, scale_f, axis_dim, rank);
            write_interleaved_pair::<F>(out0, window, inner, re, im, axis_dim, rank);
        }
        FftUnitStage::RealPost => {
            let m = param0;
            let n_freq = m + 1;
            let k = pos % n_freq;
            let window = pos / n_freq;
            let (x_re, x_im) =
                compute_real_post::<F>(in0, in1_ref, window, k, m, 2 * m, axis_dim, rank);
            write_interleaved_pair::<F>(
                out0,
                window,
                k,
                x_re * scale_f,
                x_im * scale_f,
                axis_dim,
                rank,
            );
        }
        FftUnitStage::RealUnpack => {
            let m = param0;
            let k = pos % m;
            let window = pos / m;
            let (re, im) =
                read_scaled_planar::<F>(in0, in1_ref, window, k, scale_f, axis_dim, rank);
            let out0_base = window_base_offset(&*out0, window, axis_dim, rank);
            let out0_stride = out0.stride(axis_dim);
            let out0_limit = out0.shape(axis_dim);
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
fn real_butterfly_combine<F: Float>(a_re: F, a_im: F, b_re: F, b_im: F, c: F, s: F) -> (F, F) {
    let sum_re = a_re + b_re;
    let diff_re = a_re - b_re;
    let sum_im = a_im + b_im;
    let diff_im = a_im - b_im;
    (
        F::new(0.5) * (sum_re + diff_re * s + diff_im * c),
        F::new(0.5) * (sum_im + diff_im * s - diff_re * c),
    )
}

#[cube]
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

    if k == 0 || k == m {
        let y0_re = read_axis_checked(packed_re, re_base, re_stride, re_limit, 0usize, 0usize);
        let y0_im = read_axis_checked(packed_im, im_base, im_stride, im_limit, 0usize, 0usize);
        (y0_re + select(k == 0, y0_im, -y0_im), F::new(0.0))
    } else {
        let a_re = read_axis_checked(packed_re, re_base, re_stride, re_limit, k, 0usize);
        let a_im = read_axis_checked(packed_im, im_base, im_stride, im_limit, k, 0usize);
        let b_re = read_axis_checked(packed_re, re_base, re_stride, re_limit, m - k, 0usize);
        let b_im = -read_axis_checked(packed_im, im_base, im_stride, im_limit, m - k, 0usize);
        let theta = -F::new(2.0 * PI) * F::cast_from(k) / F::cast_from(n_fft);
        real_butterfly_combine::<F>(a_re, a_im, b_re, b_im, theta.cos(), theta.sin())
    }
}

#[cube]
fn read_hermitian_pair<F: Float>(
    re_src: &Tensor<F>,
    im_src: &Tensor<F>,
    window: usize,
    k: usize,
    mirror: usize,
    spec_bins: usize,
    #[comptime] axis_dim: usize,
    #[comptime] rank: usize,
    #[comptime] im_comp: usize,
) -> (F, F, F, F) {
    let re_base = window_base_offset(re_src, window, axis_dim, rank);
    let re_stride = re_src.stride(axis_dim);
    let re_limit = re_src.shape(axis_dim).min(spec_bins);
    let im_base = window_base_offset(im_src, window, axis_dim, rank);
    let im_stride = im_src.stride(axis_dim);
    let im_limit = im_src.shape(axis_dim).min(spec_bins);
    let xr = read_axis_checked(re_src, re_base, re_stride, re_limit, k, 0usize);
    let xi = read_axis_checked(im_src, im_base, im_stride, im_limit, k, im_comp);
    let xmr = read_axis_checked(re_src, re_base, re_stride, re_limit, mirror, 0usize);
    let xmi = -read_axis_checked(im_src, im_base, im_stride, im_limit, mirror, im_comp);
    (xr, xi, xmr, xmi)
}

#[cube]
#[allow(clippy::clone_on_copy)]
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
    if k == 0 {
        let in0_base = window_base_offset(in0, window, axis_dim, rank);
        let in0_stride = in0.stride(axis_dim);
        let in0_limit = in0.shape(axis_dim);
        let x0_re = read_axis_checked(in0, in0_base, in0_stride, in0_limit, 0usize, 0usize);
        let xm_re = read_axis_checked(
            in0,
            in0_base,
            in0_stride,
            in0_limit.min(spec_bins),
            m,
            0usize,
        );
        (F::new(0.5) * (x0_re + xm_re), F::new(0.5) * (x0_re - xm_re))
    } else {
        let mirror = m - k;
        let (x_re, x_im, xm_re, xm_im) = match layout {
            FftLayout::Planar => read_hermitian_pair::<F>(
                in0,
                in1.clone().unwrap(),
                window,
                k,
                mirror,
                spec_bins,
                axis_dim,
                rank,
                0usize,
            ),
            FftLayout::Interleaved => read_hermitian_pair::<F>(
                in0, in0, window, k, mirror, spec_bins, axis_dim, rank, 1usize,
            ),
        };
        let theta = F::new(2.0 * PI) * F::cast_from(k) / F::cast_from(n_fft);
        real_butterfly_combine::<F>(x_re, x_im, xm_re, xm_im, -theta.cos(), -theta.sin())
    }
}
