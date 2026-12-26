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
    let num_butterflies = comptime!(fft_len / 2);
    let sign = F::new(comptime!(if inverse { 1.0 } else { -1.0 }));
    let two_pi = F::new(2.0 * PI);

    let mut s = 0usize;
    while s < log2_n {
        let half_m = 1usize << s;
        let m = half_m << 1usize;

        let mut b = UNIT_POS as usize;
        while b < num_butterflies {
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

            b += threads_per_cube;
        }
        sync_cube();
        s += 1usize;
    }
}

/// Executes a cube-scope shared-memory radix-2 FFT stage over every cube work item in
/// `partitioning`.
#[cube]
#[allow(
    clippy::too_many_arguments,
    reason = "device FFT microkernel receives raw input/output tensors, runtime lengths, and comptime stage metadata"
)]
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
                if comptime!(items_per_cube == 1) {
                    if base < total {
                        run_cube_work_item_two_out::<F>(
                            base,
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
                } else {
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
        }
        ComptimeOption::None => {
            for cube in partitioning {
                let base = cube.origin(work_dim);
                if comptime!(items_per_cube == 1) {
                    if base < total {
                        run_cube_work_item_one_out::<F>(
                            base,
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
                } else {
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
}

#[cube]
#[allow(
    clippy::too_many_arguments,
    clippy::clone_on_copy,
    reason = "device helper handles dual-output Direct, FourStepRadix1, and in-place FourStepRadix2 stages"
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
    match comptime!(stage) {
        FftCubeStage::Direct => {
            let in0_ref = in0.clone().unwrap();
            let in0_base = window_base_offset(in0_ref, work_idx, axis_dim, rank);
            let in0_stride = in0_ref.stride(axis_dim);
            let in0_limit = in0_ref.shape(axis_dim);
            match comptime!(kind) {
                FftKind::Complex => {
                    let in1_ref = in1.clone().unwrap();
                    let in1_base = window_base_offset(in1_ref, work_idx, axis_dim, rank);
                    let in1_stride = in1_ref.stride(axis_dim);
                    let in1_limit = in1_ref.shape(axis_dim);
                    let mut i = UNIT_POS as usize;
                    while i < fft_len {
                        let j = bit_reverse(i, log2_n);
                        shared_re[j] =
                            read_axis_checked(in0_ref, in0_base, in0_stride, in0_limit, i, 0usize);
                        shared_im[j] =
                            read_axis_checked(in1_ref, in1_base, in1_stride, in1_limit, i, 0usize);
                        i += threads_per_cube;
                    }
                }
                FftKind::RealForward => {
                    let signal_len = runtime_param as usize;
                    let mut i = UNIT_POS as usize;
                    while i < fft_len {
                        let j = bit_reverse(i, log2_n);
                        let re = if i < signal_len {
                            read_axis_checked(in0_ref, in0_base, in0_stride, in0_limit, i, 0usize)
                        } else {
                            F::new(0.0)
                        };
                        shared_re[j] = re;
                        shared_im[j] = F::new(0.0);
                        i += threads_per_cube;
                    }
                }
                FftKind::RealInverse => {}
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
            let out1_base = window_base_offset(&*out1, work_idx, axis_dim, rank);
            let out1_stride = out1.stride(axis_dim);
            let out1_limit = out1.shape(axis_dim);
            let write_len = comptime!(match kind {
                FftKind::RealForward => fft_len / 2 + 1,
                _ => fft_len,
            });
            let mut k = UNIT_POS as usize;
            while k < write_len {
                write_axis_checked(
                    out0,
                    out0_base,
                    out0_stride,
                    out0_limit,
                    k,
                    shared_re[k] * scale_f,
                    0usize,
                );
                write_axis_checked(
                    out1,
                    out1_base,
                    out1_stride,
                    out1_limit,
                    k,
                    shared_im[k] * scale_f,
                    0usize,
                );
                k += threads_per_cube;
            }
            sync_cube();
        }
        FftCubeStage::FourStepRadix1 => {
            let n2 = runtime_param as usize;
            let window = work_idx / n2;
            let n2_idx = work_idx - window * n2;
            let in0_ref = in0.clone().unwrap();
            let in0_base = window_base_offset(in0_ref, window, axis_dim, rank);
            let in0_stride = in0_ref.stride(axis_dim);
            let in0_limit = in0_ref.shape(axis_dim);

            match comptime!(layout) {
                FftLayout::Planar => {
                    let in1_ref = in1.clone().unwrap();
                    let in1_base = window_base_offset(in1_ref, window, axis_dim, rank);
                    let in1_stride = in1_ref.stride(axis_dim);
                    let in1_limit = in1_ref.shape(axis_dim);
                    let mut i = UNIT_POS as usize;
                    while i < fft_len {
                        let j = bit_reverse(i, log2_n);
                        let flat = i * n2 + n2_idx;
                        shared_re[j] = read_axis_checked(
                            in0_ref, in0_base, in0_stride, in0_limit, flat, 0usize,
                        );
                        shared_im[j] = read_axis_checked(
                            in1_ref, in1_base, in1_stride, in1_limit, flat, 0usize,
                        );
                        i += threads_per_cube;
                    }
                }
                FftLayout::Interleaved => {
                    let mut i = UNIT_POS as usize;
                    while i < fft_len {
                        let j = bit_reverse(i, log2_n);
                        let flat = i * n2 + n2_idx;
                        shared_re[j] = read_axis_checked(
                            in0_ref, in0_base, in0_stride, in0_limit, flat, 0usize,
                        );
                        shared_im[j] = read_axis_checked(
                            in0_ref, in0_base, in0_stride, in0_limit, flat, 1usize,
                        );
                        i += threads_per_cube;
                    }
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

            let out0_base = window_base_offset(&*out0, window, axis_dim, rank);
            let out0_stride = out0.stride(axis_dim);
            let out0_limit = out0.shape(axis_dim);
            let out1_base = window_base_offset(&*out1, window, axis_dim, rank);
            let out1_stride = out1.stride(axis_dim);
            let out1_limit = out1.shape(axis_dim);

            let sign = F::new(comptime!(if inverse { 1.0 } else { -1.0 }));
            let n_total = fft_len * n2;
            let two_pi = F::new(2.0 * PI);
            let mut k1 = UNIT_POS as usize;
            while k1 < fft_len {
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
                k1 += threads_per_cube;
            }
            sync_cube();
        }
        FftCubeStage::FourStepRadix2 => {
            let n1 = runtime_param as usize;
            let window = work_idx / n1;
            let k1 = work_idx - window * n1;
            let row_base = k1 * fft_len;

            let out0_base = window_base_offset(&*out0, window, axis_dim, rank);
            let out0_stride = out0.stride(axis_dim);
            let out0_limit = out0.shape(axis_dim);
            let out1_base = window_base_offset(&*out1, window, axis_dim, rank);
            let out1_stride = out1.stride(axis_dim);
            let out1_limit = out1.shape(axis_dim);

            let mut i = UNIT_POS as usize;
            while i < fft_len {
                let j = bit_reverse(i, log2_n);
                let flat = row_base + i;
                shared_re[j] =
                    read_axis_checked(&*out0, out0_base, out0_stride, out0_limit, flat, 0usize);
                shared_im[j] =
                    read_axis_checked(&*out1, out1_base, out1_stride, out1_limit, flat, 0usize);
                i += threads_per_cube;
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

            let mut k2 = UNIT_POS as usize;
            while k2 < fft_len {
                let flat = row_base + k2;
                write_axis_checked(
                    out0,
                    out0_base,
                    out0_stride,
                    out0_limit,
                    flat,
                    shared_re[k2],
                    0usize,
                );
                write_axis_checked(
                    out1,
                    out1_base,
                    out1_stride,
                    out1_limit,
                    flat,
                    shared_im[k2],
                    0usize,
                );
                k2 += threads_per_cube;
            }
            sync_cube();
        }
    }
}

#[cube]
#[allow(
    clippy::too_many_arguments,
    clippy::clone_on_copy,
    reason = "device helper handles single-output Direct interleaved and real-inverse stages"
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
    let in0_base = window_base_offset(in0_ref, work_idx, axis_dim, rank);
    let in0_stride = in0_ref.stride(axis_dim);
    let in0_limit = in0_ref.shape(axis_dim);

    match comptime!(kind) {
        FftKind::Complex => {
            let mut i = UNIT_POS as usize;
            while i < fft_len {
                let j = bit_reverse(i, log2_n);
                shared_re[j] =
                    read_axis_checked(in0_ref, in0_base, in0_stride, in0_limit, i, 0usize);
                shared_im[j] =
                    read_axis_checked(in0_ref, in0_base, in0_stride, in0_limit, i, 1usize);
                i += threads_per_cube;
            }
        }
        FftKind::RealForward => {
            let signal_len = runtime_param as usize;
            let mut i = UNIT_POS as usize;
            while i < fft_len {
                let j = bit_reverse(i, log2_n);
                let re = if i < signal_len {
                    read_axis_checked(in0_ref, in0_base, in0_stride, in0_limit, i, 0usize)
                } else {
                    F::new(0.0)
                };
                shared_re[j] = re;
                shared_im[j] = F::new(0.0);
                i += threads_per_cube;
            }
        }
        FftKind::RealInverse => {
            let spec_bins = runtime_param as usize;
            let n_freq = comptime!(fft_len / 2 + 1);
            match comptime!(layout) {
                FftLayout::Planar => {
                    let in1_ref = in1.clone().unwrap();
                    let in1_base = window_base_offset(in1_ref, work_idx, axis_dim, rank);
                    let in1_stride = in1_ref.stride(axis_dim);
                    let in1_limit = in1_ref.shape(axis_dim);
                    let mut k = UNIT_POS as usize;
                    while k < fft_len {
                        let dst = bit_reverse(k, log2_n);
                        let src_bin = select(k < n_freq, k, fft_len - k);
                        let im_sign = select(k < n_freq, F::new(1.0), F::new(-1.0));
                        let re = if src_bin < spec_bins {
                            read_axis_checked(
                                in0_ref, in0_base, in0_stride, in0_limit, src_bin, 0usize,
                            )
                        } else {
                            F::new(0.0)
                        };
                        let im = if src_bin < spec_bins {
                            read_axis_checked(
                                in1_ref, in1_base, in1_stride, in1_limit, src_bin, 0usize,
                            ) * im_sign
                        } else {
                            F::new(0.0)
                        };
                        shared_re[dst] = re;
                        shared_im[dst] = im;
                        k += threads_per_cube;
                    }
                }
                FftLayout::Interleaved => {
                    let mut k = UNIT_POS as usize;
                    while k < fft_len {
                        let dst = bit_reverse(k, log2_n);
                        let src_bin = select(k < n_freq, k, fft_len - k);
                        let im_sign = select(k < n_freq, F::new(1.0), F::new(-1.0));
                        let re = if src_bin < spec_bins {
                            read_axis_checked(
                                in0_ref, in0_base, in0_stride, in0_limit, src_bin, 0usize,
                            )
                        } else {
                            F::new(0.0)
                        };
                        let im = if src_bin < spec_bins {
                            read_axis_checked(
                                in0_ref, in0_base, in0_stride, in0_limit, src_bin, 1usize,
                            ) * im_sign
                        } else {
                            F::new(0.0)
                        };
                        shared_re[dst] = re;
                        shared_im[dst] = im;
                        k += threads_per_cube;
                    }
                }
            }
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

    let out0_base = window_base_offset(&*out0, work_idx, axis_dim, rank);
    let out0_stride = out0.stride(axis_dim);
    let out0_limit = out0.shape(axis_dim);

    match comptime!(kind) {
        FftKind::RealInverse => {
            let mut i = UNIT_POS as usize;
            while i < fft_len {
                write_axis_checked(
                    out0,
                    out0_base,
                    out0_stride,
                    out0_limit,
                    i,
                    shared_re[i] * scale_f,
                    0usize,
                );
                i += threads_per_cube;
            }
        }
        FftKind::Complex => {
            let mut k = UNIT_POS as usize;
            while k < fft_len {
                write_axis_checked(
                    out0,
                    out0_base,
                    out0_stride,
                    out0_limit,
                    k,
                    shared_re[k] * scale_f,
                    0usize,
                );
                write_axis_checked(
                    out0,
                    out0_base,
                    out0_stride,
                    out0_limit,
                    k,
                    shared_im[k] * scale_f,
                    1usize,
                );
                k += threads_per_cube;
            }
        }
        FftKind::RealForward => {
            let n_freq = comptime!(fft_len / 2 + 1);
            let mut k = UNIT_POS as usize;
            while k < n_freq {
                write_axis_checked(
                    out0,
                    out0_base,
                    out0_stride,
                    out0_limit,
                    k,
                    shared_re[k] * scale_f,
                    0usize,
                );
                write_axis_checked(
                    out0,
                    out0_base,
                    out0_stride,
                    out0_limit,
                    k,
                    shared_im[k] * scale_f,
                    1usize,
                );
                k += threads_per_cube;
            }
        }
    }
    sync_cube();
}
