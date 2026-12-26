//! Interleaved C32 complex FFT launch API.
//!
//! # Contract
//!
//! * Only F32/C32 is supported. Each logical complex element occupies two
//!   adjacent F32 scalars `[re, im]`; see [`ComplexTensorHandle`].
//! * `n_fft` must be a power of two and at least 2.
//! * Sizes at most `max_shared_fft_n^2` for the active device are supported
//!   (shared-memory path, then four-step path above the shared-memory cap).
//!   Larger sizes are **unsupported** and return
//!   [`FftError::InvalidFftLength`]; they are never silently accepted.
//! * [`FftNormalization`] is applied to every launch, in both directions:
//!   `None` = 1, `ByN` = `1 / n_fft`, `Ortho` = `1 / sqrt(n_fft)`.
//! * Caller-provided outputs must be unique allocations with a stride-ordered
//!   non-overlapping layout (dense or padded axes). Layouts whose axis spans
//!   overlap are conservatively rejected, even if their element offsets do not.
//! * Both components are addressed inside kernel address arithmetic. The
//!   allocation offset is never shifted by four bytes, so a WebGPU backend
//!   that binds resource offsets directly stays correct.

use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use cubek_std::operand::{FftLayout, FftStageKind};

use crate::{
    ComplexTensorBinding, ComplexTensorHandle, FftError, FftNormalization,
    fft::{FftMode, cfft::factor_four_step, limits::max_shared_fft_n},
    problem::{CubeFftLaunchArgs, FftProblem, UnitFftLaunchArgs, launch_cube_fft, launch_unit_fft},
};

/// Runs a C32 FFT over an interleaved complex tensor along `dim`.
///
/// `input` is consumed and a new interleaved tensor with the same logical
/// shape and strides is returned. See module docs for the supported sizes.
pub fn cfft_interleaved(
    client: &Client,
    input: ComplexTensorHandle,
    dim: usize,
    mode: FftMode,
    normalization: FftNormalization,
) -> Result<ComplexTensorHandle, FftError> {
    let shape = input.shape().to_vec();
    let _plan = cfft_plan(client, &shape, dim)?;

    let strides = input.strides().to_vec();
    ensure_non_overlapping_output_layout(&shape, &strides)?;
    let dtype = input.dtype();
    let byte_len = input
        .physical_scalar_len()
        .checked_mul(dtype.size())
        .ok_or(FftError::SizeOverflow)?;
    let output = ComplexTensorHandle::new_strided(shape, strides, client.empty(byte_len), dtype)?;

    cfft_interleaved_launch(
        client,
        input.binding(),
        output.binding(),
        dim,
        mode,
        normalization,
    )?;
    Ok(output)
}

/// Launches a C32 FFT into an interleaved output tensor.
///
/// See module docs for the supported sizes. Prefer this over
/// [`cfft_interleaved`] when the caller owns the output allocation.
pub fn cfft_interleaved_launch(
    client: &Client,
    input: ComplexTensorBinding<'_>,
    output: ComplexTensorBinding<'_>,
    dim: usize,
    mode: FftMode,
    normalization: FftNormalization,
) -> Result<(), FftError> {
    let input_shape = input.shape();
    let plan = cfft_plan(client, input_shape, dim)?;
    if output.shape() != input_shape {
        return Err(FftError::ShapeMismatch {
            name: "output",
            actual: output.shape().to_vec(),
            expected: input_shape.to_vec(),
        });
    }
    if input.is_same_tensor(&output) {
        return Err(FftError::OverlappingBindings);
    }
    ensure_non_overlapping_output_layout(output.shape(), output.strides())?;

    output.ensure_unique_output()?;
    if plan.count == 0 {
        return Ok(());
    }

    if plan.n_fft <= max_shared_fft_n(client, f32::elem_type_native()) {
        cfft_interleaved_shared_launch(client, input, output, dim, mode, normalization, plan)
    } else {
        cfft_interleaved_four_step_launch(client, input, output, dim, mode, normalization, plan)
    }
}

struct CfftPlan {
    n_fft: usize,
    count: usize,
}

fn cfft_plan(client: &Client, shape: &[usize], dim: usize) -> Result<CfftPlan, FftError> {
    validate_fft_shape(shape, dim)?;
    let n_fft = shape[dim];
    let max_n = max_shared_fft_n(client, f32::elem_type_native());
    let max_four_step_n = max_n.saturating_mul(max_n);
    if n_fft > max_four_step_n {
        return Err(FftError::InvalidFftLength { n_fft });
    }
    let count = shape
        .iter()
        .enumerate()
        .filter(|(axis, _)| *axis != dim)
        .try_fold(1usize, |count, (_, extent)| {
            count.checked_mul(*extent).ok_or(FftError::SizeOverflow)
        })?;
    u32::try_from(count).map_err(|_| FftError::SizeOverflow)?;
    Ok(CfftPlan { n_fft, count })
}

fn cfft_interleaved_shared_launch(
    client: &Client,
    input: ComplexTensorBinding<'_>,
    output: ComplexTensorBinding<'_>,
    dim: usize,
    mode: FftMode,
    normalization: FftNormalization,
    plan: CfftPlan,
) -> Result<(), FftError> {
    let scale = normalization.scale_f32(plan.n_fft)?;
    launch_cube_fft(
        client,
        CubeFftLaunchArgs {
            problem: FftProblem {
                inverse: mode.is_inverse(),
                real: false,
                stage: FftStageKind::Direct,
                layout: FftLayout::Interleaved,
                dim,
                work_count: plan.count,
                fft_len_count: plan.n_fft,
                element: f32::elem_type_native(),
            },
            in0: Some(input.tensor()),
            in1: None,
            out0: output.tensor(),
            out1: None,
            runtime_param: 0,
            scale,
        },
    )?;
    Ok(())
}

fn cfft_interleaved_four_step_launch(
    client: &Client,
    input: ComplexTensorBinding<'_>,
    output: ComplexTensorBinding<'_>,
    dim: usize,
    mode: FftMode,
    normalization: FftNormalization,
    plan: CfftPlan,
) -> Result<(), FftError> {
    let dtype = f32::elem_type_native();
    let max_n = max_shared_fft_n(client, dtype);
    let (n1, n2) = factor_four_step(plan.n_fft, max_n);
    let total = plan
        .count
        .checked_mul(plan.n_fft)
        .ok_or(FftError::SizeOverflow)?;
    u32::try_from(total).map_err(|_| FftError::SizeOverflow)?;
    let num_radix1_cubes = plan.count.checked_mul(n2).ok_or(FftError::SizeOverflow)?;
    u32::try_from(num_radix1_cubes).map_err(|_| FftError::SizeOverflow)?;
    let num_radix2_cubes = plan.count.checked_mul(n1).ok_or(FftError::SizeOverflow)?;
    u32::try_from(num_radix2_cubes).map_err(|_| FftError::SizeOverflow)?;
    let byte_len = total
        .checked_mul(dtype.size())
        .ok_or(FftError::SizeOverflow)?;
    let shape = input.shape().to_vec();
    let scratch_re = TensorHandle::new_contiguous(shape.clone(), client.empty(byte_len), dtype);
    let scratch_im = TensorHandle::new_contiguous(shape, client.empty(byte_len), dtype);
    let scale = normalization.scale_f32(plan.n_fft)?;

    launch_cube_fft(
        client,
        CubeFftLaunchArgs {
            problem: FftProblem {
                inverse: mode.is_inverse(),
                real: false,
                stage: FftStageKind::FourStepRadix1,
                layout: FftLayout::Interleaved,
                dim,
                work_count: num_radix1_cubes,
                fft_len_count: n1,
                element: dtype,
            },
            in0: Some(input.tensor()),
            in1: None,
            out0: scratch_re.clone().binding(),
            out1: Some(scratch_im.clone().binding()),
            runtime_param: n2 as u32,
            scale: 1.0,
        },
    )?;

    launch_cube_fft(
        client,
        CubeFftLaunchArgs {
            problem: FftProblem {
                inverse: mode.is_inverse(),
                real: false,
                stage: FftStageKind::FourStepRadix2,
                layout: FftLayout::Planar,
                dim,
                work_count: num_radix2_cubes,
                fft_len_count: n2,
                element: dtype,
            },
            in0: None,
            in1: None,
            out0: scratch_re.clone().binding(),
            out1: Some(scratch_im.clone().binding()),
            runtime_param: n1 as u32,
            scale: 1.0,
        },
    )?;

    launch_unit_fft(
        client,
        UnitFftLaunchArgs {
            problem: FftProblem {
                inverse: false,
                real: false,
                stage: FftStageKind::FourStepTranspose,
                layout: FftLayout::Interleaved,
                dim,
                work_count: total,
                fft_len_count: 1,
                element: dtype,
            },
            in0: scratch_re.binding(),
            in1: Some(scratch_im.binding()),
            out0: output.tensor(),
            out1: None,
            param0: n1 as u32,
            param1: n2 as u32,
            scale,
        },
    )?;
    Ok(())
}

/// Accepts stride-ordered, non-overlapping axes, including padded layouts.
/// This conservative check can also reject unusual layouts with disjoint
/// element offsets but overlapping axis spans.
pub(crate) fn ensure_non_overlapping_output_layout(
    shape: &[usize],
    strides: &[usize],
) -> Result<(), FftError> {
    if shape.contains(&0) {
        return Ok(());
    }

    let mut axes = shape
        .iter()
        .zip(strides)
        .filter_map(|(extent, stride)| (*extent > 1).then_some((*stride, *extent)))
        .collect::<Vec<_>>();
    axes.sort_unstable_by_key(|(stride, _)| *stride);

    let mut span = 0usize;
    for (stride, extent) in axes {
        if stride <= span {
            return Err(FftError::OverlappingBindings);
        }
        span = span
            .checked_add(
                (extent - 1)
                    .checked_mul(stride)
                    .ok_or(FftError::SizeOverflow)?,
            )
            .ok_or(FftError::SizeOverflow)?;
    }
    Ok(())
}

fn validate_fft_shape(shape: &[usize], dim: usize) -> Result<(), FftError> {
    if dim >= shape.len() {
        return Err(FftError::AxisOutOfBounds {
            dim,
            rank: shape.len(),
        });
    }
    let n_fft = shape[dim];
    if n_fft < 2 || !n_fft.is_power_of_two() {
        return Err(FftError::InvalidFftLength { n_fft });
    }
    Ok(())
}
