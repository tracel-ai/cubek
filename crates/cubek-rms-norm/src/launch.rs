//! Thin execution facade ([`RmsNorm`]) delegating RMSNorm and fused Add+RMSNorm to `cubek-compose`.

use cubecl::client::Client;
use cubecl::ir::ElemType;
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::Decline;
use cubecl::zspace::metadata::Metadata;
use cubecl::zspace::{Shape, Strides};
use cubek_compose::{ComposedCandidate, ComposedOp, GraphInputs, Strategy};
use cubek_std::Hardware;
use cubek_std::tensor::PlainTensor;

use crate::problem::{RmsNormProblem, WeightRows};

/// Declined when inputs are not floating-point tensors.
pub const RMS_NORM_NON_FLOAT: Decline = Decline::Unserved {
    why: "RMSNorm operates on floating-point tensors",
};

/// Declined when input, weight, or output shapes/dtypes are incompatible.
pub const RMS_NORM_SHAPE_MISMATCH: Decline = Decline::Unserved {
    why: "RMSNorm requires matching float element types and compatible row/weight shapes",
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
    /// Returns [`Decline`] if planning fails on `hw`.
    pub fn candidates(
        &self,
        hw: &Hardware,
        problem: &RmsNormProblem,
    ) -> Result<Vec<ComposedCandidate>, Decline> {
        let op = ComposedOp::<()>::new(problem.composition()).map_err(|_| Decline::Unserved {
            why: "invalid RMSNorm dimensions",
        })?;
        op.candidates(hw, &self.strategy)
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
        let out_shape = x.shape();
        let (handle, out_plain) = PlainTensor::empty_contiguous(client, out_shape, x.elem());
        self.execute_into(client, x, weight, out_plain, eps)?;
        Ok(handle)
    }

    /// Execute RMSNorm over `x` and `weight` into caller-allocated `out`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] if shapes/dtypes mismatch or planning fails.
    pub fn execute_into(
        &self,
        client: &Client,
        x: PlainTensor,
        weight: PlainTensor,
        out: PlainTensor,
        eps: f32,
    ) -> Result<(), Decline> {
        let (rows, dim, weight_mode) = validate_inputs(&x, &weight, &out)?;
        let hw = Hardware::from_client(client);
        let problem = RmsNormProblem {
            rows,
            dim,
            eps,
            elem: x.elem(),
            weight: weight_mode,
        };
        let op = ComposedOp::<()>::new(problem.composition()).map_err(|_| Decline::Unserved {
            why: "invalid RMSNorm dimensions",
        })?;

        let x_2d = as_2d_dense(client, x, rows, dim);
        let w_view = as_weight_dense(client, weight, weight_mode, rows, dim);
        let out_2d = as_2d_output(out, rows, dim)?;
        op.launch(
            client,
            &hw,
            &self.strategy,
            &GraphInputs::new(vec![x_2d, w_view], vec![out_2d]),
        )
    }

    /// Execute fused residual add + RMSNorm:
    /// `sum_out = residual + x`, `norm_out = rms_norm(sum_out, weight, eps)`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] if shapes/dtypes mismatch or planning fails.
    pub fn execute_add_rms_norm(
        &self,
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
        let (rows, dim, weight_mode) = validate_inputs(&x, &weight, &norm_out)?;
        let hw = Hardware::from_client(client);
        let problem = RmsNormProblem {
            rows,
            dim,
            eps,
            elem: x.elem(),
            weight: weight_mode,
        };
        let op = ComposedOp::<()>::new(problem.add_rms_norm_composition()).map_err(|_| {
            Decline::Unserved {
                why: "invalid Add+RMSNorm dimensions",
            }
        })?;

        let res_2d = as_2d_dense(client, residual, rows, dim);
        let x_2d = as_2d_dense(client, x, rows, dim);
        let w_view = as_weight_dense(client, weight, weight_mode, rows, dim);
        let sum_2d = as_2d_output(sum_out, rows, dim)?;
        let norm_2d = as_2d_output(norm_out, rows, dim)?;
        op.launch(
            client,
            &hw,
            &self.strategy,
            &GraphInputs::new(vec![res_2d, x_2d, w_view], vec![sum_2d, norm_2d]),
        )
    }
}

fn validate_inputs(
    x: &PlainTensor,
    weight: &PlainTensor,
    out: &PlainTensor,
) -> Result<(usize, usize, WeightRows), Decline> {
    if !matches!(x.elem(), ElemType::Float(_)) {
        return Err(RMS_NORM_NON_FLOAT);
    }
    if weight.elem() != x.elem() || out.elem() != x.elem() || out.shape() != x.shape() {
        return Err(RMS_NORM_SHAPE_MISMATCH);
    }
    let shape = x.shape();
    if shape.is_empty() {
        return Err(RMS_NORM_SHAPE_MISMATCH);
    }
    let dim = *shape.last().expect("non-empty shape");
    if dim == 0 {
        return Err(RMS_NORM_SHAPE_MISMATCH);
    }
    let rows: usize = shape[..shape.len() - 1].iter().product::<usize>().max(1);

    let w_shape = weight.shape();
    let w_total: usize = w_shape.iter().product();
    let mode = if w_total == dim {
        WeightRows::Shared
    } else if w_total == rows * dim && w_shape.last().copied() == Some(dim) {
        WeightRows::PerRow
    } else {
        return Err(RMS_NORM_SHAPE_MISMATCH);
    };

    Ok((rows, dim, mode))
}

fn as_2d_dense(client: &Client, tensor: PlainTensor, rows: usize, cols: usize) -> PlainTensor {
    let dense = if tensor.is_dense() {
        tensor
    } else {
        tensor.make_contiguous(client)
    };
    dense.viewed(Metadata::new(
        Shape::from(vec![rows, cols]),
        Strides::from(vec![cols, 1]),
    ))
}

fn as_2d_output(tensor: PlainTensor, rows: usize, cols: usize) -> Result<PlainTensor, Decline> {
    if !tensor.is_dense() {
        return Err(RMS_NORM_SHAPE_MISMATCH);
    }
    Ok(tensor.viewed(Metadata::new(
        Shape::from(vec![rows, cols]),
        Strides::from(vec![cols, 1]),
    )))
}

fn as_weight_dense(
    client: &Client,
    weight: PlainTensor,
    mode: WeightRows,
    rows: usize,
    dim: usize,
) -> PlainTensor {
    let dense = if weight.is_dense() {
        weight
    } else {
        weight.make_contiguous(client)
    };
    match mode {
        WeightRows::Shared => dense.viewed(Metadata::new(Shape::from(vec![dim]), Strides::from(vec![1]))),
        WeightRows::PerRow => dense.viewed(Metadata::new(
            Shape::from(vec![rows, dim]),
            Strides::from(vec![dim, 1]),
        )),
    }
}
