use core::f64::consts::PI;

use cubecl::tile::{Dimension, Partitioning};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_std::operand::FftLayout;

use crate::fft::base::{read_axis_checked, window_base_offset, write_axis_checked};
use crate::fft::{FftCubeStage, FftKind};

/// Reverses the lowest `log2_n` bits of `i`.
#[cube]
fn bit_reverse(i: usize, #[comptime] log2_n: usize) -> usize {
    let mut j = 0usize;
    let mut x = i;
    #[unroll]
    for _ in 0..log2_n {
        j = (j << 1usize) | (x & 1usize);
        x >>= 1usize;
    }
    j
}

/// Portable shared-memory-only radix-2 butterfly stages over an already-bit-reversed window.
///
/// Uses exclusively per-cube `Shared<[F]>` and `sync_cube()` with zero subgroup intrinsics.
#[cube]
fn fft_butterfly_parallel<F: Float>(
    shared_re: &mut Shared<[F]>,
    shared_im: &mut Shared<[F]>,
    #[comptime] fft_len: usize,
    #[comptime] log2_n: usize,
    #[comptime] threads_per_cube: usize,
    #[comptime] inverse: bool,
) {
    let num_butterflies = fft_len / 2;
    let sign = F::new(comptime!(if inverse { 1.0 } else { -1.0 }));
    let two_pi = F::new(2.0 * PI);

    for s in 0..log2_n {
        let half_m = 1usize << s;
        let m = half_m << 1usize;

        for b in range_stepped(UNIT_POS as usize, num_butterflies, threads_per_cube) {
            let group = b / half_m;
            let j = b - group * half_m;
            let i0 = group * m + j;
            let i1 = i0 + half_m;

            let theta: F = sign * two_pi * F::cast_from(j) / F::cast_from(m);
            let w_re = theta.cos();
            let w_im = theta.sin();

            let ar = shared_re[i0];
            let ai = shared_im[i0];
            let br = shared_re[i1];
            let bi = shared_im[i1];

            let tr = w_re * br - w_im * bi;
            let ti = w_re * bi + w_im * br;

            shared_re[i0] = ar + tr;
            shared_im[i0] = ai + ti;
            shared_re[i1] = ar - tr;
            shared_im[i1] = ai - ti;
        }
        sync_cube();
    }
}

/// Executes a cube-scope shared-memory radix-2 FFT stage over every cube work item in
/// `partitioning`.
#[cube]
pub(crate) fn cube_fft_microkernel<F: Float>(
    partitioning: &Partitioning,
    in0: &ComptimeOption<&Tensor<F>>,
    in1: &ComptimeOption<&Tensor<F>>,
    out0: &mut Tensor<F>,
    out1: ComptimeOption<&mut Tensor<F>>,
    total_work: u32,
    runtime_param: u32,
    scale: f32,
    #[comptime] kind: FftKind,
    #[comptime] stage: FftCubeStage,
    #[comptime] layout: FftLayout,
    #[comptime] inverse: bool,
    #[comptime] fft_len: usize,
    #[comptime] threads_per_cube: usize,
    #[comptime] work_dim: Dimension,
    #[comptime] items_per_cube: usize,
    #[comptime] axis_dim: usize,
    #[comptime] rank: usize,
) {
    let mut shared_re = Shared::<[F]>::new_slice(fft_len);
    let mut shared_im = Shared::<[F]>::new_slice(fft_len);
    let log2_n = comptime!(fft_len.trailing_zeros() as usize);
    let total = total_work as usize;
    let scale_f = F::cast_from(scale);

    #[comptime]
    match out1 {
        ComptimeOption::Some(out1_ref) => {
            for cube in partitioning {
                let base = cube.origin(work_dim);
                #[unroll(items_per_cube == 1)]
                for step in 0..items_per_cube {
                    let work_idx = base + step;
                    if work_idx < total {
                        run_cube_work_item_two_out::<F>(
                            work_idx,
                            in0,
                            in1,
                            out0,
                            out1_ref,
                            &mut shared_re,
                            &mut shared_im,
                            runtime_param,
                            scale_f,
                            kind,
                            stage,
                            layout,
                            inverse,
                            fft_len,
                            log2_n,
                            threads_per_cube,
                            axis_dim,
                            rank,
                        );
                    }
                }
            }
        }
        ComptimeOption::None => {
            for cube in partitioning {
                let base = cube.origin(work_dim);
                #[unroll(items_per_cube == 1)]
                for step in 0..items_per_cube {
                    let work_idx = base + step;
                    if work_idx < total {
                        run_cube_work_item_one_out::<F>(
                            work_idx,
                            in0,
                            in1,
                            out0,
                            &mut shared_re,
                            &mut shared_im,
                            runtime_param,
                            scale_f,
                            kind,
                            layout,
                            inverse,
                            fft_len,
                            log2_n,
                            threads_per_cube,
                            axis_dim,
                            rank,
                        );
                    }
                }
            }
        }
    }
}

#[cube]
fn load_complex_bit_reversed<F: Float>(
    re_src: &Tensor<F>,
    im_src: &Tensor<F>,
    window: usize,
    idx_offset: usize,
    idx_stride: usize,
    shared_re: &mut Shared<[F]>,
    shared_im: &mut Shared<[F]>,
    #[comptime] fft_len: usize,
    #[comptime] log2_n: usize,
    #[comptime] threads_per_cube: usize,
    #[comptime] axis_dim: usize,
    #[comptime] rank: usize,
    #[comptime] im_comp: usize,
) {
    let re_base = window_base_offset(re_src, window, axis_dim, rank);
    let re_stride = re_src.stride(axis_dim);
    let re_limit = re_src.shape(axis_dim);
    let im_base = window_base_offset(im_src, window, axis_dim, rank);
    let im_stride = im_src.stride(axis_dim);
    let im_limit = im_src.shape(axis_dim);
    for i in range_stepped(UNIT_POS as usize, fft_len, threads_per_cube) {
        let j = bit_reverse(i, log2_n);
        let flat = i * idx_stride + idx_offset;
        shared_re[j] = read_axis_checked(re_src, re_base, re_stride, re_limit, flat, 0usize);
        shared_im[j] = read_axis_checked(im_src, im_base, im_stride, im_limit, flat, im_comp);
    }
}

#[cube]
fn load_real_forward_bit_reversed<F: Float>(
    in0: &Tensor<F>,
    window: usize,
    signal_len: usize,
    shared_re: &mut Shared<[F]>,
    shared_im: &mut Shared<[F]>,
    #[comptime] fft_len: usize,
    #[comptime] log2_n: usize,
    #[comptime] threads_per_cube: usize,
    #[comptime] axis_dim: usize,
    #[comptime] rank: usize,
) {
    let base = window_base_offset(in0, window, axis_dim, rank);
    let stride = in0.stride(axis_dim);
    let limit = in0.shape(axis_dim).min(signal_len);
    for i in range_stepped(UNIT_POS as usize, fft_len, threads_per_cube) {
        let j = bit_reverse(i, log2_n);
        shared_re[j] = read_axis_checked(in0, base, stride, limit, i, 0usize);
        shared_im[j] = F::new(0.0);
    }
}

#[cube]
fn load_real_inverse_bit_reversed<F: Float>(
    re_src: &Tensor<F>,
    im_src: &Tensor<F>,
    window: usize,
    spec_bins: usize,
    shared_re: &mut Shared<[F]>,
    shared_im: &mut Shared<[F]>,
    #[comptime] fft_len: usize,
    #[comptime] log2_n: usize,
    #[comptime] threads_per_cube: usize,
    #[comptime] axis_dim: usize,
    #[comptime] rank: usize,
    #[comptime] im_comp: usize,
) {
    let n_freq = fft_len / 2 + 1;
    let re_base = window_base_offset(re_src, window, axis_dim, rank);
    let re_stride = re_src.stride(axis_dim);
    let re_limit = re_src.shape(axis_dim).min(spec_bins);
    let im_base = window_base_offset(im_src, window, axis_dim, rank);
    let im_stride = im_src.stride(axis_dim);
    let im_limit = im_src.shape(axis_dim).min(spec_bins);
    for k in range_stepped(UNIT_POS as usize, fft_len, threads_per_cube) {
        let dst = bit_reverse(k, log2_n);
        let src_bin = select(k < n_freq, k, fft_len - k);
        let im_sign = select(k < n_freq, F::new(1.0), F::new(-1.0));
        shared_re[dst] = read_axis_checked(re_src, re_base, re_stride, re_limit, src_bin, 0usize);
        shared_im[dst] =
            read_axis_checked(im_src, im_base, im_stride, im_limit, src_bin, im_comp) * im_sign;
    }
}

#[cube]
fn store_planar_axis<F: Float>(
    out0: &mut Tensor<F>,
    out1: &mut Tensor<F>,
    window: usize,
    idx_offset: usize,
    shared_re: &Shared<[F]>,
    shared_im: &Shared<[F]>,
    scale_f: F,
    #[comptime] write_len: usize,
    #[comptime] threads_per_cube: usize,
    #[comptime] axis_dim: usize,
    #[comptime] rank: usize,
    #[comptime] apply_scale: bool,
) {
    let out0_base = window_base_offset(&*out0, window, axis_dim, rank);
    let out0_stride = out0.stride(axis_dim);
    let out0_limit = out0.shape(axis_dim);
    let out1_base = window_base_offset(&*out1, window, axis_dim, rank);
    let out1_stride = out1.stride(axis_dim);
    let out1_limit = out1.shape(axis_dim);
    for k in range_stepped(UNIT_POS as usize, write_len, threads_per_cube) {
        let flat = idx_offset + k;
        let re = if apply_scale {
            shared_re[k] * scale_f
        } else {
            shared_re[k]
        };
        let im = if apply_scale {
            shared_im[k] * scale_f
        } else {
            shared_im[k]
        };
        write_axis_checked(out0, out0_base, out0_stride, out0_limit, flat, re, 0usize);
        write_axis_checked(out1, out1_base, out1_stride, out1_limit, flat, im, 0usize);
    }
}

#[cube]
fn store_twiddled_planar<F: Float>(
    out0: &mut Tensor<F>,
    out1: &mut Tensor<F>,
    window: usize,
    n2: usize,
    n2_idx: usize,
    shared_re: &Shared<[F]>,
    shared_im: &Shared<[F]>,
    #[comptime] fft_len: usize,
    #[comptime] threads_per_cube: usize,
    #[comptime] inverse: bool,
    #[comptime] axis_dim: usize,
    #[comptime] rank: usize,
) {
    let out0_base = window_base_offset(&*out0, window, axis_dim, rank);
    let out0_stride = out0.stride(axis_dim);
    let out0_limit = out0.shape(axis_dim);
    let out1_base = window_base_offset(&*out1, window, axis_dim, rank);
    let out1_stride = out1.stride(axis_dim);
    let out1_limit = out1.shape(axis_dim);
    let sign = F::new(comptime!(if inverse { 1.0 } else { -1.0 }));
    let n_total = fft_len * n2;
    let two_pi = F::new(2.0 * PI);
    for k1 in range_stepped(UNIT_POS as usize, fft_len, threads_per_cube) {
        let theta = sign * two_pi * F::cast_from(k1 * n2_idx) / F::cast_from(n_total);
        let w_re = theta.cos();
        let w_im = theta.sin();
        let ar = shared_re[k1];
        let ai = shared_im[k1];
        let flat = k1 * n2 + n2_idx;
        write_axis_checked(
            out0,
            out0_base,
            out0_stride,
            out0_limit,
            flat,
            w_re * ar - w_im * ai,
            0usize,
        );
        write_axis_checked(
            out1,
            out1_base,
            out1_stride,
            out1_limit,
            flat,
            w_re * ai + w_im * ar,
            0usize,
        );
    }
}

#[cube]
#[allow(
    clippy::clone_on_copy,
    reason = "the cube macro expands no dereference of a comptime option, only its clone"
)]
fn run_cube_work_item_two_out<F: Float>(
    work_idx: usize,
    in0: &ComptimeOption<&Tensor<F>>,
    in1: &ComptimeOption<&Tensor<F>>,
    out0: &mut Tensor<F>,
    out1: &mut Tensor<F>,
    shared_re: &mut Shared<[F]>,
    shared_im: &mut Shared<[F]>,
    runtime_param: u32,
    scale_f: F,
    #[comptime] kind: FftKind,
    #[comptime] stage: FftCubeStage,
    #[comptime] layout: FftLayout,
    #[comptime] inverse: bool,
    #[comptime] fft_len: usize,
    #[comptime] log2_n: usize,
    #[comptime] threads_per_cube: usize,
    #[comptime] axis_dim: usize,
    #[comptime] rank: usize,
) {
    let param = runtime_param as usize;
    let (window, sub_idx) = if comptime!(stage == FftCubeStage::Direct) {
        (work_idx, 0usize.runtime())
    } else {
        let w = work_idx / param;
        (w, work_idx - w * param)
    };

    match stage {
        FftCubeStage::Direct => {
            let in0_ref = in0.clone().unwrap();
            match kind {
                FftKind::Complex => {
                    load_complex_bit_reversed::<F>(
                        in0_ref,
                        in1.clone().unwrap(),
                        window,
                        0usize,
                        1usize,
                        shared_re,
                        shared_im,
                        fft_len,
                        log2_n,
                        threads_per_cube,
                        axis_dim,
                        rank,
                        0usize,
                    );
                }
                FftKind::RealForward => {
                    load_real_forward_bit_reversed::<F>(
                        in0_ref,
                        window,
                        param,
                        shared_re,
                        shared_im,
                        fft_len,
                        log2_n,
                        threads_per_cube,
                        axis_dim,
                        rank,
                    );
                }
                FftKind::RealInverse => {}
            }
        }
        FftCubeStage::FourStepRadix1 => {
            let in0_ref = in0.clone().unwrap();
            match layout {
                FftLayout::Planar => load_complex_bit_reversed::<F>(
                    in0_ref,
                    in1.clone().unwrap(),
                    window,
                    sub_idx,
                    param,
                    shared_re,
                    shared_im,
                    fft_len,
                    log2_n,
                    threads_per_cube,
                    axis_dim,
                    rank,
                    0usize,
                ),
                FftLayout::Interleaved => load_complex_bit_reversed::<F>(
                    in0_ref,
                    in0_ref,
                    window,
                    sub_idx,
                    param,
                    shared_re,
                    shared_im,
                    fft_len,
                    log2_n,
                    threads_per_cube,
                    axis_dim,
                    rank,
                    1usize,
                ),
            }
        }
        FftCubeStage::FourStepRadix2 => {
            load_complex_bit_reversed::<F>(
                &*out0,
                &*out1,
                window,
                sub_idx * fft_len,
                1usize,
                shared_re,
                shared_im,
                fft_len,
                log2_n,
                threads_per_cube,
                axis_dim,
                rank,
                0usize,
            );
        }
    }
    sync_cube();

    fft_butterfly_parallel::<F>(
        shared_re,
        shared_im,
        fft_len,
        log2_n,
        threads_per_cube,
        inverse,
    );

    match stage {
        FftCubeStage::Direct => {
            let write_len = comptime!(match kind {
                FftKind::RealForward => fft_len / 2 + 1,
                _ => fft_len,
            });
            store_planar_axis::<F>(
                out0,
                out1,
                window,
                0usize,
                &*shared_re,
                &*shared_im,
                scale_f,
                write_len,
                threads_per_cube,
                axis_dim,
                rank,
                true,
            );
        }
        FftCubeStage::FourStepRadix1 => {
            store_twiddled_planar::<F>(
                out0,
                out1,
                window,
                param,
                sub_idx,
                &*shared_re,
                &*shared_im,
                fft_len,
                threads_per_cube,
                inverse,
                axis_dim,
                rank,
            );
        }
        FftCubeStage::FourStepRadix2 => {
            store_planar_axis::<F>(
                out0,
                out1,
                window,
                sub_idx * fft_len,
                &*shared_re,
                &*shared_im,
                scale_f,
                fft_len,
                threads_per_cube,
                axis_dim,
                rank,
                false,
            );
        }
    }
    sync_cube();
}

#[cube]
#[allow(
    clippy::clone_on_copy,
    reason = "the cube macro expands no dereference of a comptime option, only its clone"
)]
fn run_cube_work_item_one_out<F: Float>(
    work_idx: usize,
    in0: &ComptimeOption<&Tensor<F>>,
    in1: &ComptimeOption<&Tensor<F>>,
    out0: &mut Tensor<F>,
    shared_re: &mut Shared<[F]>,
    shared_im: &mut Shared<[F]>,
    runtime_param: u32,
    scale_f: F,
    #[comptime] kind: FftKind,
    #[comptime] layout: FftLayout,
    #[comptime] inverse: bool,
    #[comptime] fft_len: usize,
    #[comptime] log2_n: usize,
    #[comptime] threads_per_cube: usize,
    #[comptime] axis_dim: usize,
    #[comptime] rank: usize,
) {
    let in0_ref = in0.clone().unwrap();
    let param = runtime_param as usize;

    match kind {
        FftKind::Complex => load_complex_bit_reversed::<F>(
            in0_ref,
            in0_ref,
            work_idx,
            0usize,
            1usize,
            shared_re,
            shared_im,
            fft_len,
            log2_n,
            threads_per_cube,
            axis_dim,
            rank,
            1usize,
        ),
        FftKind::RealForward => load_real_forward_bit_reversed::<F>(
            in0_ref,
            work_idx,
            param,
            shared_re,
            shared_im,
            fft_len,
            log2_n,
            threads_per_cube,
            axis_dim,
            rank,
        ),
        FftKind::RealInverse => match layout {
            FftLayout::Planar => load_real_inverse_bit_reversed::<F>(
                in0_ref,
                in1.clone().unwrap(),
                work_idx,
                param,
                shared_re,
                shared_im,
                fft_len,
                log2_n,
                threads_per_cube,
                axis_dim,
                rank,
                0usize,
            ),
            FftLayout::Interleaved => load_real_inverse_bit_reversed::<F>(
                in0_ref,
                in0_ref,
                work_idx,
                param,
                shared_re,
                shared_im,
                fft_len,
                log2_n,
                threads_per_cube,
                axis_dim,
                rank,
                1usize,
            ),
        },
    }
    sync_cube();

    fft_butterfly_parallel::<F>(
        shared_re,
        shared_im,
        fft_len,
        log2_n,
        threads_per_cube,
        inverse,
    );

    let out0_base = window_base_offset(&*out0, work_idx, axis_dim, rank);
    let out0_stride = out0.stride(axis_dim);
    let out0_limit = out0.shape(axis_dim);
    let write_len = comptime!(match kind {
        FftKind::RealForward => fft_len / 2 + 1,
        _ => fft_len,
    });
    for k in range_stepped(UNIT_POS as usize, write_len, threads_per_cube) {
        write_axis_checked(
            out0,
            out0_base,
            out0_stride,
            out0_limit,
            k,
            shared_re[k] * scale_f,
            0usize,
        );
        if comptime!(kind != FftKind::RealInverse) {
            write_axis_checked(
                out0,
                out0_base,
                out0_stride,
                out0_limit,
                k,
                shared_im[k] * scale_f,
                1usize,
            );
        }
    }
    sync_cube();
}
