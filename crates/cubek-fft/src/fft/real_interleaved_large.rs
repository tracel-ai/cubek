//! Packed-real large FFTs with interleaved spectrum boundaries.

use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use cubek_std::operand::{FftLayout, FftStageKind};

use crate::{
    ComplexTensorBinding, FftError, FftNormalization,
    fft::{
        FftMode,
        cfft::{CfftBindings, cfft_launch_any_size},
    },
    problem::{FftProblem, UnitFftLaunchArgs, launch_unit_fft},
};

#[allow(clippy::too_many_arguments)]
pub(crate) fn rfft_interleaved_large_launch(
    client: &Client,
    signal: &TensorHandle,
    spectrum: ComplexTensorBinding<'_>,
    dim: usize,
    signal_len: u32,
    normalization: FftNormalization,
    n_fft: usize,
    packed: usize,
    post: usize,
) -> Result<(), FftError> {
    let dtype = f32::elem_type_native();
    let m = n_fft / 2;
    let packed_shape = signal
        .shape()
        .iter()
        .enumerate()
        .map(|(axis, &extent)| if axis == dim { m } else { extent })
        .collect::<Vec<_>>();
    let bytes = packed
        .checked_mul(dtype.size())
        .ok_or(FftError::SizeOverflow)?;
    let packed_re = TensorHandle::new_contiguous(packed_shape.clone(), client.empty(bytes), dtype);
    let packed_im = TensorHandle::new_contiguous(packed_shape, client.empty(bytes), dtype);
    let scale = normalization.scale_f32(n_fft)?;

    launch_unit_fft(
        client,
        UnitFftLaunchArgs {
            problem: FftProblem {
                inverse: false,
                real: false,
                stage: FftStageKind::RealPack,
                layout: FftLayout::Planar,
                dim,
                work_count: packed,
                fft_len_count: 1,
                element: dtype,
            },
            in0: signal.clone().binding(),
            in1: None,
            out0: packed_re.clone().binding(),
            out1: Some(packed_im.clone().binding()),
            param0: m as u32,
            param1: signal_len,
            scale: 1.0,
        },
    )?;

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

    launch_unit_fft(
        client,
        UnitFftLaunchArgs {
            problem: FftProblem {
                inverse: false,
                real: false,
                stage: FftStageKind::RealPost,
                layout: FftLayout::Interleaved,
                dim,
                work_count: post,
                fft_len_count: 1,
                element: dtype,
            },
            in0: packed_re.binding(),
            in1: Some(packed_im.binding()),
            out0: spectrum.tensor(),
            out1: None,
            param0: m as u32,
            param1: 0,
            scale,
        },
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn irfft_interleaved_large_launch(
    client: &Client,
    spectrum: ComplexTensorBinding<'_>,
    signal: &TensorHandle,
    dim: usize,
    spec_bins: u32,
    normalization: FftNormalization,
    n_fft: usize,
    packed: usize,
) -> Result<(), FftError> {
    let dtype = f32::elem_type_native();
    let m = n_fft / 2;
    let packed_shape = signal
        .shape()
        .iter()
        .enumerate()
        .map(|(axis, &extent)| if axis == dim { m } else { extent })
        .collect::<Vec<_>>();
    let bytes = packed
        .checked_mul(dtype.size())
        .ok_or(FftError::SizeOverflow)?;
    let packed_re = TensorHandle::new_contiguous(packed_shape.clone(), client.empty(bytes), dtype);
    let packed_im = TensorHandle::new_contiguous(packed_shape, client.empty(bytes), dtype);

    launch_unit_fft(
        client,
        UnitFftLaunchArgs {
            problem: FftProblem {
                inverse: false,
                real: false,
                stage: FftStageKind::RealPre,
                layout: FftLayout::Interleaved,
                dim,
                work_count: packed,
                fft_len_count: 1,
                element: dtype,
            },
            in0: spectrum.tensor(),
            in1: None,
            out0: packed_re.clone().binding(),
            out1: Some(packed_im.clone().binding()),
            param0: m as u32,
            param1: spec_bins,
            scale: 1.0,
        },
    )?;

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
        FftMode::Inverse,
    )?;

    let adjustment = match normalization {
        FftNormalization::None => n_fft as f32,
        FftNormalization::ByN => 1.0,
        FftNormalization::Ortho => (n_fft as f32).sqrt(),
    };
    let scale = adjustment / m as f32;

    launch_unit_fft(
        client,
        UnitFftLaunchArgs {
            problem: FftProblem {
                inverse: false,
                real: false,
                stage: FftStageKind::RealUnpack,
                layout: FftLayout::Planar,
                dim,
                work_count: packed,
                fft_len_count: 1,
                element: dtype,
            },
            in0: packed_re.binding(),
            in1: Some(packed_im.binding()),
            out0: signal.clone().binding(),
            out1: None,
            param0: m as u32,
            param1: 0,
            scale,
        },
    )?;
    Ok(())
}
