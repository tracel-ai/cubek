//! Thin execution facade ([`RmsNorm`]) delegating RMSNorm and fused Add+RMSNorm to `cubek-compose`.

use cubecl::client::Client;
use cubecl::ir::ElemType;
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::Decline;
use cubecl::zspace::metadata::Metadata;
use cubecl::zspace::{Shape, Strides};
use cubek_compose::{ComposedCandidate, ComposedOp, GraphInputs, Relayout, Strategy};
use cubek_std::Hardware;
use cubek_std::tensor::PlainTensor;

use crate::problem::{RmsNormProblem, WeightRows};

/// Declined when inputs are not floating-point tensors.
pub const RMS_NORM_NON_FLOAT: Decline = Decline::Unserved {
    why: "RMSNorm operates on floating-point tensors",
};

/// Declined when input, weight, or output shapes or element types are incompatible.
pub const RMS_NORM_SHAPE_MISMATCH: Decline = Decline::Unserved {
    why: "RMSNorm requires non-empty matching float shapes and compatible weight shape",
};

/// Declined when an output tensor cannot be viewed as a 2-D `[rows, dim]` layout.
pub const RMS_NORM_OUTPUT_LAYOUT_UNSUPPORTED: Decline = Decline::Unserved {
    why: "RMSNorm output layout cannot be viewed as a 2-D row-normalized tensor",
};

/// Tensors for fused residual add + RMSNorm (`sum_out = residual + x`, `norm_out = rms_norm(sum_out)`).
#[derive(Debug, Clone)]
pub struct AddRmsNormTensors {
    pub residual: PlainTensor,
    pub x: PlainTensor,
    pub weight: PlainTensor,
    pub sum_out: PlainTensor,
    pub norm_out: PlainTensor,
}

/// RMSNorm operation facade (`out = x / sqrt(mean(x²) + eps) · weight`).
///
/// # Assumptions
///
/// All tensors passed to an execution call reside on `client`'s device, and outputs do not alias
/// inputs other than explicitly supported in-place calls.
///
/// # Guarantees
///
/// Computes RMSNorm (and fused residual addition) via `cubek-compose`, or declines with a specific
/// cause when operands fall outside the operation's domain.
#[derive(Debug, Clone, Default)]
pub struct RmsNorm {
    strategy: Strategy,
}

impl RmsNorm {
    /// Create an [`RmsNorm`] facade using `strategy`.
    pub fn new(strategy: Strategy) -> Self {
        Self { strategy }
    }

    /// Enumerate ranked autotune candidates for `problem` on `hw`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] if `problem` is invalid or no plan is admitted on `hw`.
    pub fn candidates(
        &self,
        hw: &Hardware,
        problem: &RmsNormProblem,
    ) -> Result<Vec<ComposedCandidate>, Decline> {
        RmsNormExecutor::candidates(&self.strategy, hw, problem)
    }

    /// Execute RMSNorm over `x` and `weight`, allocating and returning the normalized output.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] if shapes/dtypes mismatch or planning fails.
    pub fn execute(
        &self,
        client: &Client,
        x: PlainTensor,
        weight: PlainTensor,
        eps: f32,
    ) -> Result<TensorHandle, Decline> {
        RmsNormExecutor::execute(&self.strategy, client, x, weight, eps)
    }

    /// Execute RMSNorm over `x` and `weight` into caller-allocated `out`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] if shapes/dtypes mismatch, output layout is unsupported, or planning fails.
    pub fn execute_into(
        &self,
        client: &Client,
        x: PlainTensor,
        weight: PlainTensor,
        out: PlainTensor,
        eps: f32,
    ) -> Result<(), Decline> {
        RmsNormExecutor::execute_into(&self.strategy, client, x, weight, out, eps)
    }

    /// Execute fused residual add + RMSNorm:
    /// `sum_out = residual + x`, `norm_out = rms_norm(sum_out, weight, eps)`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] if shapes/dtypes mismatch, output layout is unsupported, or planning fails.
    pub fn execute_add_rms_norm(
        &self,
        client: &Client,
        tensors: AddRmsNormTensors,
        eps: f32,
    ) -> Result<(), Decline> {
        RmsNormExecutor::execute_add_rms_norm(&self.strategy, client, tensors, eps)
    }
}

struct RmsNormExecutor;

impl RmsNormExecutor {
    fn candidates(
        strategy: &Strategy,
        hw: &Hardware,
        problem: &RmsNormProblem,
    ) -> Result<Vec<ComposedCandidate>, Decline> {
        if !matches!(problem.elem, ElemType::Float(_)) {
            return Err(RMS_NORM_NON_FLOAT);
        }
        let comp = problem.composition().map_err(|_| RMS_NORM_SHAPE_MISMATCH)?;
        let op = ComposedOp::<()>::new(comp).map_err(|_| RMS_NORM_SHAPE_MISMATCH)?;
        op.candidates(hw, &problem.formats(), strategy)
    }

    fn execute(
        strategy: &Strategy,
        client: &Client,
        x: PlainTensor,
        weight: PlainTensor,
        eps: f32,
    ) -> Result<TensorHandle, Decline> {
        let out_shape = x.shape();
        validate_shapes(
            x.elem(),
            &out_shape,
            weight.elem(),
            &weight.shape(),
            x.elem(),
            &out_shape,
        )?;
        let (handle, out_plain) = PlainTensor::empty_contiguous(client, out_shape, x.elem());
        Self::execute_into(strategy, client, x, weight, out_plain, eps)?;
        Ok(handle)
    }

    fn execute_into(
        strategy: &Strategy,
        client: &Client,
        x: PlainTensor,
        weight: PlainTensor,
        out: PlainTensor,
        eps: f32,
    ) -> Result<(), Decline> {
        let (row_count, dim_count, weight_mode) = validate_shapes(
            x.elem(),
            &x.shape(),
            weight.elem(),
            &weight.shape(),
            out.elem(),
            &out.shape(),
        )?;
        let hw = Hardware::from_client(client);
        let problem = RmsNormProblem {
            row_count,
            dim_count,
            eps,
            elem: x.elem(),
            weight: weight_mode,
        };
        let comp = problem.composition().map_err(|_| RMS_NORM_SHAPE_MISMATCH)?;
        let op = ComposedOp::<()>::new(comp).map_err(|_| RMS_NORM_SHAPE_MISMATCH)?;

        let x_2d = as_2d_input(client, &hw, x, row_count, dim_count)?;
        let w_view = as_weight_input(client, &hw, weight, weight_mode, row_count, dim_count)?;
        let out_2d = as_2d_output(out, row_count, dim_count)?;
        let inputs = GraphInputs::new(vec![x_2d, w_view], vec![out_2d])
            .with_scalars(problem.scalars().to_vec());
        op.launch(client, &hw, strategy, &inputs)
    }

    fn execute_add_rms_norm(
        strategy: &Strategy,
        client: &Client,
        tensors: AddRmsNormTensors,
        eps: f32,
    ) -> Result<(), Decline> {
        let AddRmsNormTensors {
            residual,
            x,
            weight,
            sum_out,
            norm_out,
        } = tensors;
        if residual.shape() != x.shape()
            || residual.elem() != x.elem()
            || sum_out.shape() != x.shape()
            || sum_out.elem() != x.elem()
        {
            return Err(RMS_NORM_SHAPE_MISMATCH);
        }
        let (row_count, dim_count, weight_mode) = validate_shapes(
            x.elem(),
            &x.shape(),
            weight.elem(),
            &weight.shape(),
            norm_out.elem(),
            &norm_out.shape(),
        )?;
        let hw = Hardware::from_client(client);
        let problem = RmsNormProblem {
            row_count,
            dim_count,
            eps,
            elem: x.elem(),
            weight: weight_mode,
        };
        let comp = problem
            .add_rms_norm_composition()
            .map_err(|_| RMS_NORM_SHAPE_MISMATCH)?;
        let op = ComposedOp::<()>::new(comp).map_err(|_| RMS_NORM_SHAPE_MISMATCH)?;

        let res_2d = as_2d_input(client, &hw, residual, row_count, dim_count)?;
        let x_2d = as_2d_input(client, &hw, x, row_count, dim_count)?;
        let w_view = as_weight_input(client, &hw, weight, weight_mode, row_count, dim_count)?;
        let sum_2d = as_2d_output(sum_out, row_count, dim_count)?;
        let norm_2d = as_2d_output(norm_out, row_count, dim_count)?;
        let inputs = GraphInputs::new(vec![res_2d, x_2d, w_view], vec![sum_2d, norm_2d])
            .with_scalars(problem.scalars().to_vec());
        op.launch(client, &hw, strategy, &inputs)
    }
}

fn validate_shapes(
    x_elem: ElemType,
    x_shape: &[usize],
    w_elem: ElemType,
    w_shape: &[usize],
    out_elem: ElemType,
    out_shape: &[usize],
) -> Result<(usize, usize, WeightRows), Decline> {
    if !matches!(x_elem, ElemType::Float(_)) {
        return Err(RMS_NORM_NON_FLOAT);
    }
    if w_elem != x_elem || out_elem != x_elem || out_shape != x_shape {
        return Err(RMS_NORM_SHAPE_MISMATCH);
    }
    let Some(&dim_count) = x_shape.last() else {
        return Err(RMS_NORM_SHAPE_MISMATCH);
    };
    let row_count: usize = x_shape[..x_shape.len() - 1].iter().product();
    if row_count == 0 || dim_count == 0 {
        return Err(RMS_NORM_SHAPE_MISMATCH);
    }
    let mode = classify_weight_shape(x_shape, w_shape, dim_count)?;
    Ok((row_count, dim_count, mode))
}

fn classify_weight_shape(
    x_shape: &[usize],
    w_shape: &[usize],
    dim_count: usize,
) -> Result<WeightRows, Decline> {
    let is_shared = w_shape.last() == Some(&dim_count)
        && w_shape[..w_shape.len() - 1].iter().all(|&extent| extent == 1);
    if is_shared {
        return Ok(WeightRows::Shared);
    }
    if w_shape == x_shape {
        return Ok(WeightRows::PerRow);
    }
    Err(RMS_NORM_SHAPE_MISMATCH)
}

fn materialize_contiguous(
    client: &Client,
    hw: &Hardware,
    tensor: PlainTensor,
) -> Result<PlainTensor, Decline> {
    if tensor.meta().is_tiled() {
        let (_, dst) = PlainTensor::empty_contiguous(client, tensor.shape(), tensor.elem());
        Relayout::run(client, hw, tensor, dst.clone(), &Strategy::Heuristic)?;
        return Ok(dst);
    }
    if tensor.is_dense() {
        return Ok(tensor);
    }
    Ok(tensor.make_contiguous(client))
}

fn as_2d_input(
    client: &Client,
    hw: &Hardware,
    tensor: PlainTensor,
    rows: usize,
    cols: usize,
) -> Result<PlainTensor, Decline> {
    let dense = materialize_contiguous(client, hw, tensor)?;
    Ok(dense.viewed(Metadata::new(
        Shape::from(vec![rows, cols]),
        Strides::from(vec![cols, 1]),
    )))
}

fn as_2d_output(tensor: PlainTensor, rows: usize, cols: usize) -> Result<PlainTensor, Decline> {
    let meta = tensor.meta();
    if meta.is_tiled() || !tensor.is_nonoverlapping() {
        return Err(RMS_NORM_OUTPUT_LAYOUT_UNSUPPORTED);
    }
    if meta.shape().len() == 2 {
        return Ok(tensor);
    }
    if !tensor.is_dense() {
        return Err(RMS_NORM_OUTPUT_LAYOUT_UNSUPPORTED);
    }
    Ok(tensor.viewed(Metadata::new(
        Shape::from(vec![rows, cols]),
        Strides::from(vec![cols, 1]),
    )))
}

fn as_weight_input(
    client: &Client,
    hw: &Hardware,
    weight: PlainTensor,
    mode: WeightRows,
    rows: usize,
    dim: usize,
) -> Result<PlainTensor, Decline> {
    let dense = materialize_contiguous(client, hw, weight)?;
    let meta = match mode {
        WeightRows::Shared => Metadata::new(Shape::from(vec![dim]), Strides::from(vec![1])),
        WeightRows::PerRow => Metadata::new(Shape::from(vec![rows, dim]), Strides::from(vec![dim, 1])),
    };
    Ok(dense.viewed(meta))
}

#[cfg(test)]
mod tests {
    use cubecl::ir::{FloatKind, IntKind};

    use super::*;

    const F32: ElemType = ElemType::Float(FloatKind::F32);
    const I32: ElemType = ElemType::Int(IntKind::I32);

    #[test]
    fn declines_non_float_inputs() {
        assert_eq!(
            validate_shapes(I32, &[2, 8], I32, &[8], I32, &[2, 8]).unwrap_err(),
            RMS_NORM_NON_FLOAT
        );
    }

    #[test]
    fn declines_zero_rows_and_zero_dim() {
        assert_eq!(
            validate_shapes(F32, &[0, 8], F32, &[8], F32, &[0, 8]).unwrap_err(),
            RMS_NORM_SHAPE_MISMATCH
        );
        assert_eq!(
            validate_shapes(F32, &[2, 0], F32, &[0], F32, &[2, 0]).unwrap_err(),
            RMS_NORM_SHAPE_MISMATCH
        );
    }

    #[test]
    fn declines_incompatible_weight_shape_even_when_element_count_matches() {
        assert_eq!(
            validate_shapes(F32, &[2, 4], F32, &[2, 2], F32, &[2, 4]).unwrap_err(),
            RMS_NORM_SHAPE_MISMATCH
        );
        assert_eq!(
            validate_shapes(F32, &[2, 8], F32, &[7], F32, &[2, 8]).unwrap_err(),
            RMS_NORM_SHAPE_MISMATCH
        );
    }

    #[test]
    fn accepts_shared_and_per_row_weights() {
        assert_eq!(
            validate_shapes(F32, &[2, 3, 8], F32, &[8], F32, &[2, 3, 8]).unwrap(),
            (6, 8, WeightRows::Shared)
        );
        assert_eq!(
            validate_shapes(F32, &[2, 3, 8], F32, &[1, 1, 8], F32, &[2, 3, 8]).unwrap(),
            (6, 8, WeightRows::Shared)
        );
        assert_eq!(
            validate_shapes(F32, &[2, 8], F32, &[2, 8], F32, &[2, 8]).unwrap(),
            (2, 8, WeightRows::PerRow)
        );
    }
}
