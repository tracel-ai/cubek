//! Real-valued FFT with an intra-cube-parallel radix-2 Cooley-Tukey decomposition.

use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use cubek_std::operand::{FftLayout, FftStageKind};

use crate::fft::{limits::max_shared_fft_n, rfft_large::rfft_large_launch};
use crate::problem::{CubeFftLaunchArgs, FftProblem, launch_cube_fft};

/// Real-valued Fast Fourier Transform.
pub fn rfft(
    client: &Client,
    signal: TensorHandle,
    dim: usize,
    dtype: ElemType,
) -> (TensorHandle, TensorHandle) {
    assert!(
        dim < signal.shape().len(),
        "dim must be between 0 and {}",
        signal.shape().len()
    );
    assert!(
        signal.shape()[dim].is_power_of_two(),
        "RFFT requires power-of-2 length"
    );
    let mut spectrum_shape = signal.shape().clone();
    spectrum_shape[dim] = signal.shape()[dim] / 2 + 1;

    let spectrum_re = TensorHandle::new_contiguous(
        spectrum_shape.clone(),
        client.empty(spectrum_shape.iter().product::<usize>() * dtype.size()),
        dtype,
    );

    let spectrum_im = TensorHandle::new_contiguous(
        spectrum_shape.clone(),
        client.empty(spectrum_shape.iter().product::<usize>() * dtype.size()),
        dtype,
    );

    rfft_launch(
        client,
        signal.binding(),
        spectrum_re.clone().binding(),
        spectrum_im.clone().binding(),
        dim,
        dtype,
    )
    .unwrap();

    (spectrum_re, spectrum_im)
}

/// Launches the RFFT transform.
#[allow(clippy::result_large_err)]
pub fn rfft_launch(
    client: &Client,
    signal: TensorBinding,
    spectrum_re: TensorBinding,
    spectrum_im: TensorBinding,
    dim: usize,
    dtype: ElemType,
) -> Result<(), LaunchError> {
    let signal_len = signal.shape[dim];
    rfft_launch_padded(
        client,
        signal,
        spectrum_re,
        spectrum_im,
        dim,
        signal_len,
        dtype,
    )
}

/// Launches the RFFT transform while treating samples at `signal_len..n_fft` as zero.
#[allow(clippy::result_large_err)]
pub fn rfft_launch_padded(
    client: &Client,
    signal: TensorBinding,
    spectrum_re: TensorBinding,
    spectrum_im: TensorBinding,
    dim: usize,
    signal_len: usize,
    dtype: ElemType,
) -> Result<(), LaunchError> {
    assert!(
        spectrum_re.shape == spectrum_im.shape,
        "spectrum real and imaginary shapes must match"
    );
    assert!(dim < signal.shape.len(), "dim must be in bounds");

    assert!(
        spectrum_re.shape[dim] >= 2,
        "RFFT spectrum dimension must contain at least DC and Nyquist bins"
    );
    let n_fft = (spectrum_re.shape[dim] - 1) * 2;
    assert!(n_fft.is_power_of_two(), "RFFT requires power-of-2 length");
    assert!(n_fft >= 2, "RFFT requires n_fft >= 2");
    assert!(
        signal_len <= signal.shape[dim],
        "signal_len ({signal_len}) must be <= signal dimension ({})",
        signal.shape[dim]
    );
    assert!(
        signal_len <= n_fft,
        "signal_len ({signal_len}) must be <= n_fft ({n_fft})"
    );

    let count: usize = signal
        .shape
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != dim)
        .map(|(_, e)| *e)
        .product();
    if count == 0 {
        return Ok(());
    }

    if n_fft > max_shared_fft_n(client, dtype) {
        return rfft_large_launch(
            client,
            signal,
            spectrum_re,
            spectrum_im,
            dim,
            signal_len,
            dtype,
        );
    }

    launch_cube_fft(
        client,
        CubeFftLaunchArgs {
            problem: FftProblem {
                inverse: false,
                real: true,
                stage: FftStageKind::Direct,
                layout: FftLayout::Planar,
                dim,
                work_count: count,
                fft_len_count: n_fft,
                element: dtype,
            },
            in0: Some(signal),
            in1: None,
            out0: spectrum_re,
            out1: Some(spectrum_im),
            runtime_param: signal_len as u32,
            scale: 1.0,
        },
    )
}
