//! Inverse real F32 FFT from an interleaved C32 half-spectrum.

use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use cubek_std::operand::{FftLayout, FftStageKind};

use crate::{
    ComplexTensorBinding, FftError, FftNormalization,
    complex::ensure_unique_output,
    fft::{
        cfft_interleaved::ensure_non_overlapping_output_layout, limits::max_shared_fft_n,
        real_interleaved_large::irfft_interleaved_large_launch,
    },
    problem::{CubeFftLaunchArgs, FftProblem, launch_cube_fft},
};

/// Launch an inverse real FFT, treating spectrum bins at `spec_bins..n_fft/2+1`
/// as zero. The output axis contains `n_fft` real samples. `None` leaves the
/// inverse unnormalized, while `ByN` and `Ortho` scale by `1/N` and `1/sqrt(N)`.
pub fn irfft_interleaved_launch_padded(
    client: &Client,
    spectrum: ComplexTensorBinding<'_>,
    signal: &TensorHandle,
    dim: usize,
    spec_bins: usize,
    normalization: FftNormalization,
) -> Result<(), FftError> {
    let shape = signal.shape();
    if signal.dtype != f32::elem_type_native() {
        return Err(FftError::UnsupportedDtype {
            actual: signal.dtype,
        });
    }
    let &n_fft = shape.get(dim).ok_or(FftError::AxisOutOfBounds {
        dim,
        rank: shape.len(),
    })?;
    let scale = normalization.scale_f32(n_fft)?;
    if spectrum.shape().len() != shape.len()
        || spectrum
            .shape()
            .iter()
            .enumerate()
            .any(|(axis, &extent)| axis != dim && extent != shape[axis])
    {
        let mut expected = shape.to_vec();
        if dim < spectrum.shape().len() {
            expected[dim] = spectrum.shape()[dim];
        }
        return Err(FftError::ShapeMismatch {
            name: "spectrum",
            actual: spectrum.shape().to_vec(),
            expected,
        });
    }
    let n_freq = n_fft / 2 + 1;
    let available = spectrum.shape()[dim].min(n_freq);
    if spec_bins == 0 || spec_bins > available {
        return Err(FftError::InvalidLength {
            name: "spec_bins",
            value: spec_bins,
            min: 1,
            max: available,
        });
    }
    ensure_non_overlapping_output_layout(shape, signal.strides())?;
    let max_shared = max_shared_fft_n(client, f32::elem_type_native());
    let max_n_fft = max_shared.saturating_mul(max_shared).saturating_mul(2);
    if n_fft > max_n_fft {
        return Err(FftError::FftLengthExceedsDeviceLimit { n_fft, max_n_fft });
    }
    let count = shape
        .iter()
        .enumerate()
        .filter(|(axis, _)| *axis != dim)
        .try_fold(1usize, |count, (_, extent)| {
            count.checked_mul(*extent).ok_or(FftError::SizeOverflow)
        })?;
    let packed = count.checked_mul(n_fft / 2).ok_or(FftError::SizeOverflow)?;
    u32::try_from(count).map_err(|_| FftError::SizeOverflow)?;
    let spec_bins_u32 = u32::try_from(spec_bins).map_err(|_| FftError::SizeOverflow)?;
    u32::try_from(packed).map_err(|_| FftError::SizeOverflow)?;
    ensure_unique_output(signal)?;
    if count == 0 {
        return Ok(());
    }
    if n_fft > max_shared {
        return irfft_interleaved_large_launch(
            client,
            spectrum,
            signal,
            dim,
            spec_bins_u32,
            normalization,
            n_fft,
            packed,
        );
    }
    launch_cube_fft(
        client,
        CubeFftLaunchArgs {
            problem: FftProblem {
                inverse: true,
                real: true,
                stage: FftStageKind::Direct,
                layout: FftLayout::Interleaved,
                dim,
                work_count: count,
                fft_len_count: n_fft,
                element: f32::elem_type_native(),
            },
            in0: Some(spectrum.tensor()),
            in1: None,
            out0: signal.clone().binding(),
            out1: None,
            runtime_param: spec_bins_u32,
            scale,
        },
    )?;
    Ok(())
}
