//! Real F32 FFT into an interleaved C32 half-spectrum.

use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use cubek_std::operand::{FftLayout, FftStageKind};

use crate::{
    ComplexTensorBinding, FftError, FftNormalization,
    fft::{
        cfft_interleaved::ensure_non_overlapping_output_layout, limits::max_shared_fft_n,
        real_interleaved_large::rfft_interleaved_large_launch,
    },
    problem::{CubeFftLaunchArgs, FftProblem, launch_cube_fft},
};

/// Launch a real F32 FFT, treating samples at `signal_len..n_fft` as zero.
/// The output axis contains `n_fft/2 + 1` complex bins; normalization is
/// applied in both the shared and packed-real paths.
pub fn rfft_interleaved_launch_padded(
    client: &Client,
    signal: &TensorHandle,
    spectrum: ComplexTensorBinding<'_>,
    dim: usize,
    signal_len: usize,
    normalization: FftNormalization,
) -> Result<(), FftError> {
    let shape = signal.shape();
    if signal.dtype != f32::elem_type_native() {
        return Err(FftError::UnsupportedDtype {
            actual: signal.dtype,
        });
    }
    if dim >= shape.len() {
        return Err(FftError::AxisOutOfBounds {
            dim,
            rank: shape.len(),
        });
    }
    let n_freq = *spectrum.shape().get(dim).ok_or(FftError::AxisOutOfBounds {
        dim,
        rank: spectrum.shape().len(),
    })?;
    let n_fft = n_freq
        .checked_sub(1)
        .and_then(|n| n.checked_mul(2))
        .ok_or(FftError::InvalidFftLength { n_fft: 0 })?;
    let scale = normalization.scale_f32(n_fft)?;
    let mut expected = shape.to_vec();
    expected[dim] = n_freq;
    if spectrum.shape() != expected {
        return Err(FftError::ShapeMismatch {
            name: "spectrum",
            actual: spectrum.shape().to_vec(),
            expected,
        });
    }
    ensure_non_overlapping_output_layout(spectrum.shape(), spectrum.strides())?;
    if signal_len > shape[dim] || signal_len > n_fft {
        return Err(FftError::InvalidLength {
            name: "signal_len",
            value: signal_len,
            min: 0,
            max: shape[dim].min(n_fft),
        });
    }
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
    let post = count.checked_mul(n_freq).ok_or(FftError::SizeOverflow)?;
    u32::try_from(count).map_err(|_| FftError::SizeOverflow)?;
    let signal_len_u32 = u32::try_from(signal_len).map_err(|_| FftError::SizeOverflow)?;
    u32::try_from(packed).map_err(|_| FftError::SizeOverflow)?;
    u32::try_from(post).map_err(|_| FftError::SizeOverflow)?;
    spectrum.ensure_unique_output()?;
    if count == 0 {
        return Ok(());
    }
    if n_fft > max_shared {
        return rfft_interleaved_large_launch(
            client,
            signal,
            spectrum,
            dim,
            signal_len_u32,
            normalization,
            n_fft,
            packed,
            post,
        );
    }
    launch_cube_fft(
        client,
        CubeFftLaunchArgs {
            problem: FftProblem {
                inverse: false,
                real: true,
                stage: FftStageKind::Direct,
                layout: FftLayout::Interleaved,
                dim,
                work_count: count,
                fft_len_count: n_fft,
                element: f32::elem_type_native(),
            },
            in0: Some(signal.clone().binding()),
            in1: None,
            out0: spectrum.tensor(),
            out1: None,
            runtime_param: signal_len_u32,
            scale,
        },
    )?;
    Ok(())
}
