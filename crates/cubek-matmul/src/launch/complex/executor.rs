//! Complex `C32` matrix multiplication lowered to four real `f32` matrix multiplications.

use crate::{
    definition::{MatmulElems, MatmulGlobalElems, MatmulProblem, MatmulSetupError},
    launch::launch_ref,
    strategy::Strategy,
};
use cubecl::{
    client::Client,
    ir::{ComplexKind, ElemType},
    prelude::*,
    zspace::{Shape, Strides, Tiling},
};
use cubek_std::{Hardware, InputBinding, MatrixLayout};

use super::compose::{
    ComplexComposeProblem, UnitComplexComposeRoutine, UnitComplexComposeRoutineSettings,
};
use super::extract::{
    C32Part, ComplexExtractProblem, UnitComplexExtractRoutine, UnitComplexExtractRoutineSettings,
};

/// Options for `C32` complex matrix multiplication.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ComplexMatmulOptions {
    /// Whether to conjugate `lhs` before contracting.
    pub lhs_conj: bool,
    /// Whether to conjugate `rhs` before contracting.
    pub rhs_conj: bool,
}

/// Executes a `C32` complex matrix multiplication via four real `f32` matrix multiplications.
pub struct ComplexMatmulExecutor;

impl ComplexMatmulExecutor {
    /// Validates `lhs`, `rhs`, and `out`, lowers the complex product to four real `f32` matmuls
    /// under `strategy`, and composes the result into `out`.
    #[allow(clippy::result_large_err)]
    pub fn execute(
        strategy: &Strategy,
        client: &Client,
        lhs: InputBinding,
        rhs: InputBinding,
        out: TensorBinding,
        dtypes: &MatmulElems,
        options: ComplexMatmulOptions,
    ) -> Result<(), MatmulSetupError> {
        validate_c32_globals(dtypes)?;
        validate_normal_input("lhs", &lhs)?;
        validate_normal_input("rhs", &rhs)?;
        validate_rank("lhs", lhs.shape())?;
        validate_rank("rhs", rhs.shape())?;
        validate_rank("out", &out.shape)?;
        if out.tiling.is_tiled() {
            return Err(MatmulSetupError::InvalidConfig(Box::new(
                "complex GEMM does not support storage-tiled output",
            )));
        }
        let lhs_shape = lhs.shape().as_slice();
        let rhs_shape = rhs.shape().as_slice();
        let out_shape = out.shape.as_slice();
        if lhs_shape[lhs_shape.len() - 1] != rhs_shape[rhs_shape.len() - 2]
            || lhs_shape[lhs_shape.len() - 2] != out_shape[out_shape.len() - 2]
            || rhs_shape[rhs_shape.len() - 1] != out_shape[out_shape.len() - 1]
            || MatmulProblem::broadcast_batches(
                &lhs_shape[..lhs_shape.len() - 2],
                &rhs_shape[..rhs_shape.len() - 2],
            )
            .as_deref()
                != Some(&out_shape[..out_shape.len() - 2])
        {
            return Err(MatmulSetupError::InvalidConfig(Box::new(
                "complex GEMM contraction, output, or batch shape mismatch",
            )));
        }
        validate_storage("lhs", lhs.data())?;
        validate_storage("rhs", rhs.data())?;
        validate_storage("out", &out)?;
        validate_output_strides(&out)?;

        let hw = Hardware::from_client(client);
        let mut lhs_real = extract_part(
            &hw,
            client,
            lhs.data(),
            C32Part::Real,
            MatrixLayout::RowMajor,
        )?;
        let mut lhs_imag = extract_part(
            &hw,
            client,
            lhs.data(),
            C32Part::Imag,
            MatrixLayout::RowMajor,
        )?;
        let mut rhs_real = extract_part(
            &hw,
            client,
            rhs.data(),
            C32Part::Real,
            MatrixLayout::ColMajor,
        )?;
        let mut rhs_imag = extract_part(
            &hw,
            client,
            rhs.data(),
            C32Part::Imag,
            MatrixLayout::ColMajor,
        )?;
        // The real matmul batch layout expects one stride per output batch axis.
        for binding in [&mut lhs_real, &mut lhs_imag, &mut rhs_real, &mut rhs_imag] {
            while binding.shape.len() < out.shape.len() {
                binding.shape.insert(0, 1);
                binding.strides.insert(0, 0);
            }
        }

        let out_shape = out.shape.clone();
        let out_strides = dense_matrix_strides(out_shape.as_slice(), MatrixLayout::RowMajor)?;
        let real_pos = scratch_like(client, &out_shape, &out_strides)?;
        let real_neg = scratch_like(client, &out_shape, &out_strides)?;
        let imag_left = scratch_like(client, &out_shape, &out_strides)?;
        let imag_right = scratch_like(client, &out_shape, &out_strides)?;

        let f32_type = f32::elem_type_native();
        let fresh_real_dtypes = || {
            MatmulElems::from_globals(&MatmulGlobalElems {
                lhs: f32_type,
                rhs: f32_type,
                out: f32_type,
            })
        };

        // Pass a fresh `MatmulElems` to each real launch so stage-dtype adjustments from one
        // launch never leak into subsequent launches.
        let mut dtypes_rr = fresh_real_dtypes();
        launch_ref(
            strategy,
            client,
            InputBinding::new(lhs_real.clone(), f32_type),
            InputBinding::new(rhs_real.clone(), f32_type),
            real_pos.clone(),
            &mut dtypes_rr,
        )?;
        let mut dtypes_ii = fresh_real_dtypes();
        launch_ref(
            strategy,
            client,
            InputBinding::new(lhs_imag.clone(), f32_type),
            InputBinding::new(rhs_imag.clone(), f32_type),
            real_neg.clone(),
            &mut dtypes_ii,
        )?;
        let mut dtypes_ri = fresh_real_dtypes();
        launch_ref(
            strategy,
            client,
            InputBinding::new(lhs_real, f32_type),
            InputBinding::new(rhs_imag, f32_type),
            imag_left.clone(),
            &mut dtypes_ri,
        )?;
        let mut dtypes_ir = fresh_real_dtypes();
        launch_ref(
            strategy,
            client,
            InputBinding::new(lhs_imag, f32_type),
            InputBinding::new(rhs_real, f32_type),
            imag_right.clone(),
            &mut dtypes_ir,
        )?;

        compose_parts(
            &hw,
            client,
            &out,
            &real_pos,
            &real_neg,
            &imag_left,
            &imag_right,
            options,
        )
    }
}

/// Launch a `C32` matmul by lowering to four real `F32` matmuls.
///
/// The output matrix shape must match the product, with NumPy-style batch
/// broadcasting; output reshaping is not supported by this C32 entry point.
///
/// # Errors
///
/// Returns [`MatmulSetupError::InvalidConfig`] when any operand is quantized, storage-tiled,
/// not `C32`, has rank below 2, has mismatched contraction/batch/output shapes, has out-of-bounds
/// or overlapping output strides, or overflows element/stride arithmetic; returns a setup error
/// from the underlying real `f32` matmul or complex extract/compose routine if preparation fails.
#[allow(clippy::result_large_err)]
pub fn launch_c32_ref(
    strategy: &Strategy,
    client: &Client,
    lhs: InputBinding,
    rhs: InputBinding,
    out: TensorBinding,
    dtypes: &mut MatmulElems,
    options: ComplexMatmulOptions,
) -> Result<(), MatmulSetupError> {
    ComplexMatmulExecutor::execute(strategy, client, lhs, rhs, out, dtypes, options)
}

#[allow(clippy::result_large_err)]
fn extract_part(
    hw: &Hardware,
    client: &Client,
    input: &TensorBinding,
    part: C32Part,
    layout: MatrixLayout,
) -> Result<TensorBinding, MatmulSetupError> {
    let strides = dense_matrix_strides(input.shape.as_slice(), layout)?;
    let out = scratch_like(client, &input.shape, &strides)?;
    let element_count = logical_len(input.shape.as_slice())?;
    let blueprint = UnitComplexExtractRoutine::prepare(
        hw,
        &ComplexExtractProblem {
            element_count,
            rank: input.shape.len(),
            part,
        },
        &UnitComplexExtractRoutineSettings::default(),
    )?;
    UnitComplexExtractRoutine::launch(client, &blueprint, input, &out);
    Ok(out)
}

#[allow(clippy::result_large_err, clippy::too_many_arguments)]
fn compose_parts(
    hw: &Hardware,
    client: &Client,
    out: &TensorBinding,
    real_pos: &TensorBinding,
    real_neg: &TensorBinding,
    imag_left: &TensorBinding,
    imag_right: &TensorBinding,
    options: ComplexMatmulOptions,
) -> Result<(), MatmulSetupError> {
    let element_count = logical_len(out.shape.as_slice())?;
    let blueprint = UnitComplexComposeRoutine::prepare(
        hw,
        &ComplexComposeProblem {
            element_count,
            rank: out.shape.len(),
            lhs_conj: options.lhs_conj,
            rhs_conj: options.rhs_conj,
        },
        &UnitComplexComposeRoutineSettings::default(),
    )?;
    UnitComplexComposeRoutine::launch(
        client, &blueprint, out, real_pos, real_neg, imag_left, imag_right,
    );
    Ok(())
}

#[allow(clippy::result_large_err)]
fn validate_normal_input(name: &'static str, input: &InputBinding) -> Result<(), MatmulSetupError> {
    match input {
        InputBinding::Normal(binding, dtype)
            if *dtype == c32_elem_type() && !binding.tiling.is_tiled() =>
        {
            Ok(())
        }
        InputBinding::Normal(binding, _) if binding.tiling.is_tiled() => {
            Err(MatmulSetupError::InvalidConfig(Box::new(format!(
                "complex GEMM {name} does not support storage-tiled input"
            ))))
        }
        InputBinding::Normal(_, dtype) => Err(MatmulSetupError::InvalidConfig(Box::new(format!(
            "complex GEMM {name} must use C32 storage, got {dtype:?}"
        )))),
        InputBinding::Quantized { .. } => Err(MatmulSetupError::InvalidConfig(Box::new(format!(
            "complex GEMM {name} does not support quantized input"
        )))),
    }
}

#[allow(clippy::result_large_err)]
fn validate_c32_globals(dtypes: &MatmulElems) -> Result<(), MatmulSetupError> {
    let c32_type = c32_elem_type();
    if dtypes.lhs_global != c32_type
        || dtypes.rhs_global != c32_type
        || dtypes.acc_global != c32_type
    {
        return Err(MatmulSetupError::InvalidConfig(Box::new(format!(
            "complex GEMM dtypes must be C32, got lhs={:?}, rhs={:?}, out={:?}",
            dtypes.lhs_global, dtypes.rhs_global, dtypes.acc_global
        ))));
    }
    Ok(())
}

#[allow(clippy::result_large_err)]
fn validate_rank(name: &'static str, shape: &Shape) -> Result<(), MatmulSetupError> {
    if shape.len() < 2 {
        return Err(MatmulSetupError::InvalidConfig(Box::new(format!(
            "complex GEMM {name} must have rank at least 2"
        ))));
    }
    Ok(())
}

#[allow(clippy::result_large_err)]
fn validate_storage(name: &str, tensor: &TensorBinding) -> Result<(), MatmulSetupError> {
    let invalid = || {
        MatmulSetupError::InvalidConfig(Box::new(format!(
            "complex GEMM {name} shape/strides exceed C32 binding"
        )))
    };
    let shape = tensor.shape.as_slice();
    let strides = &tensor.strides[..];
    let binding = &tensor.handle;
    let start = binding.offset_start.unwrap_or(0);
    let end = binding.offset_end.unwrap_or(0);
    if shape.len() != strides.len()
        || shape.contains(&0)
        || !start.is_multiple_of(8)
        || !end.is_multiple_of(8)
        || start
            .checked_add(end)
            .is_none_or(|total| total > binding.size)
    {
        return Err(invalid());
    }
    let available = (binding.size - start - end) / 8;
    let highest = shape
        .iter()
        .zip(strides)
        .try_fold(0usize, |pos, (&dim, &stride)| {
            pos.checked_add((dim - 1).checked_mul(stride)?)
        });
    if highest
        .and_then(|pos| pos.checked_add(1))
        .is_none_or(|needed| needed as u64 > available)
    {
        return Err(invalid());
    }
    Ok(())
}

#[allow(clippy::result_large_err)]
fn validate_output_strides(out: &TensorBinding) -> Result<(), MatmulSetupError> {
    validate_output_shape_and_strides(&out.shape, &out.strides)
}

#[allow(clippy::result_large_err)]
fn validate_output_shape_and_strides(
    shape: &[usize],
    strides: &[usize],
) -> Result<(), MatmulSetupError> {
    let mut axes: Vec<_> = shape.iter().zip(strides.iter()).collect();
    axes.sort_by_key(|(_, stride)| **stride);
    // Cumulative occupied span of all axes processed so far (1 + max reachable offset):
    // a `[2, 2]` output with strides `[3, 2]` reaches `{0, 2, 3, 5}` (span 1 -> 3 -> 6) and is
    // valid, whereas `[2, 2, 2]` with strides `[3, 2, 1]` reaches `3` from both `(0, 1, 1)` and
    // `(1, 0, 0)` (span 1 -> 2 -> 4, then stride 3 < 4) and is rejected.
    let mut span = 1usize;
    for (&dim, &stride) in axes {
        if dim > 1 {
            if stride < span {
                return Err(MatmulSetupError::InvalidConfig(Box::new(
                    "complex GEMM output strides overlap",
                )));
            }
            span = (dim - 1)
                .checked_mul(stride)
                .and_then(|v| v.checked_add(span))
                .ok_or_else(|| {
                    MatmulSetupError::InvalidConfig(Box::new(
                        "complex GEMM output strides overflow",
                    ))
                })?;
        }
    }
    Ok(())
}

#[allow(clippy::result_large_err)]
fn scratch_like(
    client: &Client,
    shape: &Shape,
    strides: &Strides,
) -> Result<TensorBinding, MatmulSetupError> {
    let len = logical_len(shape.as_slice())?;
    let bytes = len
        .checked_mul(f32::elem_type_native().size())
        .ok_or_else(|| {
            MatmulSetupError::InvalidConfig(Box::new("complex GEMM scratch size overflow"))
        })?;
    let handle = client.empty(bytes).binding();
    Ok(TensorBinding {
        handle,
        strides: strides.clone(),
        shape: shape.clone(),
        tiling: Tiling::UNTILED,
    })
}

#[allow(clippy::result_large_err)]
fn dense_matrix_strides(
    shape: &[usize],
    layout: MatrixLayout,
) -> Result<Strides, MatmulSetupError> {
    let rank = shape.len();
    let mut strides = vec![0usize; rank];
    let rows = shape[rank - 2];
    let cols = shape[rank - 1];
    match layout {
        MatrixLayout::RowMajor => {
            strides[rank - 2] = cols;
            strides[rank - 1] = 1;
        }
        MatrixLayout::ColMajor => {
            strides[rank - 2] = 1;
            strides[rank - 1] = rows;
        }
    }
    let mut batch_stride = rows.checked_mul(cols).ok_or_else(|| {
        MatmulSetupError::InvalidConfig(Box::new("complex GEMM batch stride overflow"))
    })?;
    for axis in (0..rank - 2).rev() {
        strides[axis] = batch_stride;
        batch_stride = batch_stride.checked_mul(shape[axis]).ok_or_else(|| {
            MatmulSetupError::InvalidConfig(Box::new("complex GEMM batch stride overflow"))
        })?;
    }
    Ok(Strides::new(&strides))
}

#[allow(clippy::result_large_err)]
fn logical_len(shape: &[usize]) -> Result<usize, MatmulSetupError> {
    shape.iter().try_fold(1usize, |acc, dim| {
        acc.checked_mul(*dim).ok_or_else(|| {
            MatmulSetupError::InvalidConfig(Box::new("complex GEMM logical length overflow"))
        })
    })
}

fn c32_elem_type() -> ElemType {
    ElemType::Complex(ComplexKind::C32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_non_overlapping_gapped_output_strides() {
        // Reaches offsets {0, 2, 3, 5}.
        assert!(validate_output_shape_and_strides(&[2, 2], &[3, 2]).is_ok());
    }

    #[test]
    fn rejects_rank3_overlapping_output_strides() {
        // Coordinates (0, 1, 1) and (1, 0, 0) both map to offset 3.
        assert!(validate_output_shape_and_strides(&[2, 2, 2], &[3, 2, 1]).is_err());
    }

    #[test]
    fn rejects_broadcast_zero_stride_output() {
        assert!(validate_output_shape_and_strides(&[2, 2], &[0, 1]).is_err());
    }
}
