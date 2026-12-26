//! Inverse real-valued FFT with an intra-cube-parallel radix-2 decomposition.

use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use cubek_std::operand::{FftLayout, FftStageKind};

use crate::fft::{limits::max_shared_fft_n, rfft_large::irfft_large_launch};
use crate::problem::{CubeFftLaunchArgs, FftProblem, launch_cube_fft};

/// Inverse Real-valued Fast Fourier Transform.
pub fn irfft(
    client: &Client,
    spectrum_re: TensorHandle,
    spectrum_im: TensorHandle,
    dim: usize,
    dtype: ElemType,
) -> TensorHandle {
    assert!(
        spectrum_re.shape() == spectrum_im.shape(),
        "Spectrum's real and imaginary parts should be the same shape, got {:?} and {:?}",
        spectrum_re.shape(),
        spectrum_im.shape()
    );

    let mut signal_shape = spectrum_re.shape().clone();
    signal_shape[dim] = (spectrum_re.shape()[dim] - 1) * 2;
    let num_elems = signal_shape.iter().product::<usize>();
    let signal = TensorHandle::new_contiguous(
        signal_shape.clone(),
        client.empty(num_elems * dtype.size()),
        dtype,
    );

    irfft_launch(
        client,
        spectrum_re.binding(),
        spectrum_im.binding(),
        signal.clone().binding(),
        dim,
        dtype,
    )
    .unwrap();

    signal
}

/// Launches the IRFFT transform.
#[allow(clippy::result_large_err)]
pub fn irfft_launch(
    client: &Client,
    spectrum_re: TensorBinding,
    spectrum_im: TensorBinding,
    signal: TensorBinding,
    dim: usize,
    dtype: ElemType,
) -> Result<(), LaunchError> {
    let spec_bins = spectrum_re.shape[dim];
    irfft_launch_padded(
        client,
        spectrum_re,
        spectrum_im,
        signal,
        dim,
        spec_bins,
        dtype,
    )
}

/// Launches the IRFFT transform while treating bins at `spec_bins..n_freq` as zero.
#[allow(clippy::result_large_err)]
pub fn irfft_launch_padded(
    client: &Client,
    spectrum_re: TensorBinding,
    spectrum_im: TensorBinding,
    signal: TensorBinding,
    dim: usize,
    spec_bins: usize,
    dtype: ElemType,
) -> Result<(), LaunchError> {
    assert!(
        spectrum_re.shape == spectrum_im.shape,
        "spectrum real and imaginary shapes must match"
    );
    assert!(dim < signal.shape.len(), "dim must be in bounds");

    let n_fft = signal.shape[dim];
    assert!(n_fft.is_power_of_two(), "IRFFT requires power-of-2 length");
    assert!(n_fft >= 2, "IRFFT requires n_fft >= 2");
    let n_freq = n_fft / 2 + 1;
    assert!(
        spec_bins <= spectrum_re.shape[dim],
        "spec_bins ({spec_bins}) must be <= spectrum dimension ({})",
        spectrum_re.shape[dim]
    );
    assert!(spec_bins >= 1, "spec_bins must be >= 1");
    assert!(
        spec_bins <= n_freq,
        "spec_bins ({spec_bins}) must be <= n_fft / 2 + 1 ({n_freq})"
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
        return irfft_large_launch(
            client,
            spectrum_re,
            spectrum_im,
            signal,
            dim,
            spec_bins,
            dtype,
        );
    }

    launch_cube_fft(
        client,
        CubeFftLaunchArgs {
            problem: FftProblem {
                inverse: true,
                real: true,
                stage: FftStageKind::Direct,
                layout: FftLayout::Planar,
                dim,
                work_count: count,
                fft_len_count: n_fft,
                element: dtype,
            },
            in0: Some(spectrum_re),
            in1: Some(spectrum_im),
            out0: signal,
            out1: None,
            runtime_param: spec_bins as u32,
            scale: 1.0 / n_fft as f32,
        },
    )
}
