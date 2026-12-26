//! Large-`n_fft` RFFT / IRFFT via the packed-real decomposition.

use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use cubek_std::operand::{FftLayout, FftStageKind};

use crate::fft::{
    FftMode,
    cfft::{CfftBindings, cfft_launch_any_size},
};
use crate::problem::{FftProblem, UnitFftLaunchArgs, launch_unit_fft};

/// Forward large-`n_fft` RFFT. Shapes:
/// * `signal`: (..., <= n_fft) real.
/// * `spectrum_re`, `spectrum_im`: (..., n_fft/2 + 1) complex.
#[allow(clippy::result_large_err)]
pub(crate) fn rfft_large_launch(
    client: &Client,
    signal: TensorBinding,
    spectrum_re: TensorBinding,
    spectrum_im: TensorBinding,
    dim: usize,
    signal_len: usize,
    dtype: ElemType,
) -> Result<(), LaunchError> {
    let n_fft = (spectrum_re.shape[dim] - 1) * 2;
    let m = n_fft / 2;
    let count: usize = signal
        .shape
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != dim)
        .map(|(_, e)| *e)
        .product();

    let packed_shape: Vec<usize> = signal
        .shape
        .iter()
        .enumerate()
        .map(|(i, &s)| if i == dim { m } else { s })
        .collect();
    let packed_elems: usize = packed_shape.iter().product();
    let packed_re = TensorHandle::new_contiguous(
        packed_shape.clone(),
        client.empty(packed_elems * dtype.size()),
        dtype,
    );
    let packed_im = TensorHandle::new_contiguous(
        packed_shape,
        client.empty(packed_elems * dtype.size()),
        dtype,
    );

    // Step 1: pack x -> y.
    launch_unit_fft(
        client,
        UnitFftLaunchArgs {
            problem: FftProblem {
                inverse: false,
                real: false,
                stage: FftStageKind::RealPack,
                layout: FftLayout::Planar,
                dim,
                work_count: count * m,
                fft_len_count: 1,
                element: dtype,
            },
            in0: signal,
            in1: None,
            out0: packed_re.clone().binding(),
            out1: Some(packed_im.clone().binding()),
            param0: m as u32,
            param1: signal_len as u32,
            scale: 1.0,
        },
    )?;

    // Step 2: Y = FFT_M(y).
    cfft_launch_any_size(
        client,
        CfftBindings {
            input_re: packed_re.clone().binding(),
            input_im: packed_im.clone().binding(),
            output_re: packed_re.clone().binding(),
            output_im: packed_im.clone().binding(),
        },
        dim,
        dtype,
        FftMode::Forward,
    )?;

    // Step 3: recover half-spectrum X from Y.
    let n_freq = m + 1;
    launch_unit_fft(
        client,
        UnitFftLaunchArgs {
            problem: FftProblem {
                inverse: false,
                real: false,
                stage: FftStageKind::RealPost,
                layout: FftLayout::Planar,
                dim,
                work_count: count * n_freq,
                fft_len_count: 1,
                element: dtype,
            },
            in0: packed_re.binding(),
            in1: Some(packed_im.binding()),
            out0: spectrum_re,
            out1: Some(spectrum_im),
            param0: m as u32,
            param1: 0,
            scale: 1.0,
        },
    )
}

/// Inverse large-`n_fft` IRFFT. Shapes:
/// * `spectrum_re`, `spectrum_im`: (..., n_fft/2 + 1) complex.
/// * `signal`: (..., n_fft) real.
#[allow(clippy::result_large_err)]
pub(crate) fn irfft_large_launch(
    client: &Client,
    spectrum_re: TensorBinding,
    spectrum_im: TensorBinding,
    signal: TensorBinding,
    dim: usize,
    spec_bins: usize,
    dtype: ElemType,
) -> Result<(), LaunchError> {
    let n_fft = signal.shape[dim];
    let m = n_fft / 2;
    let count: usize = signal
        .shape
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != dim)
        .map(|(_, e)| *e)
        .product();

    let packed_shape: Vec<usize> = signal
        .shape
        .iter()
        .enumerate()
        .map(|(i, &s)| if i == dim { m } else { s })
        .collect();
    let packed_elems: usize = packed_shape.iter().product();
    let packed_in_re = TensorHandle::new_contiguous(
        packed_shape.clone(),
        client.empty(packed_elems * dtype.size()),
        dtype,
    );
    let packed_in_im = TensorHandle::new_contiguous(
        packed_shape.clone(),
        client.empty(packed_elems * dtype.size()),
        dtype,
    );
    let packed_out_re = TensorHandle::new_contiguous(
        packed_shape.clone(),
        client.empty(packed_elems * dtype.size()),
        dtype,
    );
    let packed_out_im = TensorHandle::new_contiguous(
        packed_shape,
        client.empty(packed_elems * dtype.size()),
        dtype,
    );

    // Step 1: build packed Y from half-spectrum X.
    launch_unit_fft(
        client,
        UnitFftLaunchArgs {
            problem: FftProblem {
                inverse: false,
                real: false,
                stage: FftStageKind::RealPre,
                layout: FftLayout::Planar,
                dim,
                work_count: count * m,
                fft_len_count: 1,
                element: dtype,
            },
            in0: spectrum_re,
            in1: Some(spectrum_im),
            out0: packed_in_re.clone().binding(),
            out1: Some(packed_in_im.clone().binding()),
            param0: m as u32,
            param1: spec_bins as u32,
            scale: 1.0,
        },
    )?;

    // Step 2: y = IFFT_M(Y).
    cfft_launch_any_size(
        client,
        CfftBindings {
            input_re: packed_in_re.binding(),
            input_im: packed_in_im.binding(),
            output_re: packed_out_re.clone().binding(),
            output_im: packed_out_im.clone().binding(),
        },
        dim,
        dtype,
        FftMode::Inverse,
    )?;

    // Step 3: unpack y into real x with 1/M normalization.
    launch_unit_fft(
        client,
        UnitFftLaunchArgs {
            problem: FftProblem {
                inverse: false,
                real: false,
                stage: FftStageKind::RealUnpack,
                layout: FftLayout::Planar,
                dim,
                work_count: count * m,
                fft_len_count: 1,
                element: dtype,
            },
            in0: packed_out_re.binding(),
            in1: Some(packed_out_im.binding()),
            out0: signal,
            out1: None,
            param0: m as u32,
            param1: 0,
            scale: 1.0 / m as f32,
        },
    )
}
