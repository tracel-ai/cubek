//! Batched 1D complex FFT, also used internally by the large-`n_fft`
//! real-FFT paths.

use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use cubek_std::operand::{FftLayout, FftStageKind};

use crate::fft::{FftMode, limits::max_shared_fft_n};
use crate::problem::{
    CubeFftLaunchArgs, FftProblem, UnitFftLaunchArgs, launch_cube_fft, launch_unit_fft,
};

/// Pre-allocated input/output buffers for [`cfft_launch_any_size`]. All four
/// tensors must be contiguous and share the same shape.
pub struct CfftBindings {
    pub input_re: TensorBinding,
    pub input_im: TensorBinding,
    pub output_re: TensorBinding,
    pub output_im: TensorBinding,
}

#[derive(Clone, Copy)]
struct CfftPlan {
    dim: usize,
    count: usize,
    n_fft: usize,
    fft_mode: FftMode,
}

/// Factor `n_fft = N1 * N2` for the four-step FFT. Both factors are powers
/// of two, both `<= max_shared_n_fft`, and the split is as balanced as
/// possible.
pub(crate) fn factor_four_step(n_fft: usize, max_shared_n_fft: usize) -> (usize, usize) {
    assert!(
        n_fft.is_power_of_two(),
        "four-step needs power-of-two n_fft"
    );
    let log2_n = n_fft.trailing_zeros() as usize;
    let max_log2 = max_shared_n_fft.trailing_zeros() as usize;
    let log2_n1 = log2_n / 2;
    let log2_n2 = log2_n - log2_n1;
    let (log2_n1, log2_n2) = if log2_n2 > max_log2 {
        (log2_n - max_log2, max_log2)
    } else {
        (log2_n1, log2_n2)
    };
    assert!(
        log2_n1 <= max_log2 && log2_n2 <= max_log2,
        "four-step cannot handle n_fft = {n_fft} with max shared-mem n = {max_shared_n_fft}",
    );
    (1 << log2_n1, 1 << log2_n2)
}

/// Complex FFT along `dim`. `input_re`/`input_im` must have identical
/// contiguous shapes with a power-of-two length along `dim`; the returned
/// `(re, im)` share that shape.
///
/// Both directions are unnormalized, so `Inverse` after `Forward` scales by
/// `n` (the length along `dim`); divide by `n` yourself if you need it.
pub fn cfft(
    client: &Client,
    input_re: TensorHandle,
    input_im: TensorHandle,
    dim: usize,
    dtype: ElemType,
    fft_mode: FftMode,
) -> (TensorHandle, TensorHandle) {
    assert!(
        input_re.shape() == input_im.shape(),
        "real and imaginary inputs must have the same shape, got {:?} and {:?}",
        input_re.shape(),
        input_im.shape()
    );
    assert!(
        dim < input_re.shape().len(),
        "dim must be between 0 and {}",
        input_re.shape().len()
    );
    assert!(
        input_re.shape()[dim].is_power_of_two(),
        "CFFT requires power-of-2 length"
    );

    let shape = input_re.shape().clone();
    let num_elems = shape.iter().product::<usize>();

    let output_re =
        TensorHandle::new_contiguous(shape.clone(), client.empty(num_elems * dtype.size()), dtype);
    let output_im =
        TensorHandle::new_contiguous(shape.clone(), client.empty(num_elems * dtype.size()), dtype);

    cfft_launch_any_size(
        client,
        CfftBindings {
            input_re: input_re.binding(),
            input_im: input_im.binding(),
            output_re: output_re.clone().binding(),
            output_im: output_im.clone().binding(),
        },
        dim,
        dtype,
        fft_mode,
    )
    .unwrap();

    (output_re, output_im)
}

/// Entry point: complex FFT of `input` into `output`, along `dim`.
/// `input` and `output` must be contiguous and have identical shape. The
/// caller may safely pass the same buffer for input and output (aliasing is
/// allowed for the small path; the large path does its own scratch
/// management).
#[allow(clippy::result_large_err)]
pub fn cfft_launch_any_size(
    client: &Client,
    bindings: CfftBindings,
    dim: usize,
    dtype: ElemType,
    fft_mode: FftMode,
) -> Result<(), LaunchError> {
    let n_fft = bindings.input_re.shape[dim];
    assert!(n_fft.is_power_of_two(), "cfft needs power-of-two n_fft");
    assert!(n_fft >= 2);
    let count: usize = bindings
        .input_re
        .shape
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != dim)
        .map(|(_, e)| *e)
        .product();
    if count == 0 {
        return Ok(());
    }
    let plan = CfftPlan {
        dim,
        count,
        n_fft,
        fft_mode,
    };

    if n_fft <= max_shared_fft_n(client, dtype) {
        cfft_shared_launch(client, bindings, dtype, plan)
    } else {
        cfft_four_step_launch(client, bindings, dtype, plan)
    }
}

#[allow(clippy::result_large_err)]
fn cfft_shared_launch(
    client: &Client,
    bindings: CfftBindings,
    dtype: ElemType,
    plan: CfftPlan,
) -> Result<(), LaunchError> {
    launch_cube_fft(
        client,
        CubeFftLaunchArgs {
            problem: FftProblem {
                inverse: plan.fft_mode.is_inverse(),
                real: false,
                stage: FftStageKind::Direct,
                layout: FftLayout::Planar,
                dim: plan.dim,
                work_count: plan.count,
                fft_len_count: plan.n_fft,
                element: dtype,
            },
            in0: Some(bindings.input_re),
            in1: Some(bindings.input_im),
            out0: bindings.output_re,
            out1: Some(bindings.output_im),
            runtime_param: 0,
            scale: 1.0,
        },
    )
}

#[allow(clippy::result_large_err)]
fn cfft_four_step_launch(
    client: &Client,
    bindings: CfftBindings,
    dtype: ElemType,
    plan: CfftPlan,
) -> Result<(), LaunchError> {
    let max_n = max_shared_fft_n(client, dtype);
    let (n1, n2) = factor_four_step(plan.n_fft, max_n);

    let scratch_shape: Vec<usize> = bindings.input_re.shape.to_vec();
    let elems: usize = scratch_shape.iter().product();
    let scratch_re = TensorHandle::new_contiguous(
        scratch_shape.clone(),
        client.empty(elems * dtype.size()),
        dtype,
    );
    let scratch_im =
        TensorHandle::new_contiguous(scratch_shape, client.empty(elems * dtype.size()), dtype);

    // Step 1: strided FFT_{N1} with fused Cooley-Tukey twiddle.
    launch_cube_fft(
        client,
        CubeFftLaunchArgs {
            problem: FftProblem {
                inverse: plan.fft_mode.is_inverse(),
                real: false,
                stage: FftStageKind::FourStepRadix1,
                layout: FftLayout::Planar,
                dim: plan.dim,
                work_count: plan.count * n2,
                fft_len_count: n1,
                element: dtype,
            },
            in0: Some(bindings.input_re),
            in1: Some(bindings.input_im),
            out0: scratch_re.clone().binding(),
            out1: Some(scratch_im.clone().binding()),
            runtime_param: n2 as u32,
            scale: 1.0,
        },
    )?;

    // Step 2: contiguous in-place FFT_{N2}.
    launch_cube_fft(
        client,
        CubeFftLaunchArgs {
            problem: FftProblem {
                inverse: plan.fft_mode.is_inverse(),
                real: false,
                stage: FftStageKind::FourStepRadix2,
                layout: FftLayout::Planar,
                dim: plan.dim,
                work_count: plan.count * n1,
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

    // Step 3: transpose (N1, N2) -> (N2, N1) into natural output order.
    launch_unit_fft(
        client,
        UnitFftLaunchArgs {
            problem: FftProblem {
                inverse: false,
                real: false,
                stage: FftStageKind::FourStepTranspose,
                layout: FftLayout::Planar,
                dim: plan.dim,
                work_count: plan.count * plan.n_fft,
                fft_len_count: 1,
                element: dtype,
            },
            in0: scratch_re.binding(),
            in1: Some(scratch_im.binding()),
            out0: bindings.output_re,
            out1: Some(bindings.output_im),
            param0: n1 as u32,
            param1: n2 as u32,
            scale: 1.0,
        },
    )
}
