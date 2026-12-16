//! Thin tiled convolution facade (`ConvTensors`, `ConvLauncher`) delegating to `cubek-compose`.

use cubecl::client::Client;
use cubecl::prelude::TensorBinding;
use cubecl::tile::launch::Decline;
use cubek_compose::{ComposedOp, GraphInputs, Strategy};
use cubek_matmul::definition::MatmulElems;
use cubek_std::Hardware;
use cubek_std::tensor::PlainTensor;

use crate::components::ConvolutionOperation;
use crate::kernels::tiled::microkernel::ConvMicrokernelSet;
use crate::kernels::tiled::problem::{ConvRoutineKind, ConvTransform, TiledConvProblem};
use crate::launch::{ConvolutionInputs, SpatialWindow};

/// Declined when tiled convolution receives incompatible tensor shapes or non-contiguous layouts.
pub const CONV_TILED_INVALID: Decline = Decline::Unserved {
    why: "tiled convolution requires valid 1-D..3-D NHWC/NDHWC shapes and contiguous tensors",
};

/// Validated tensors and problem specification for a tiled compositional convolution launch.
pub struct ConvTensors {
    client: Client,
    problem: TiledConvProblem,
    lhs: PlainTensor,
    rhs: PlainTensor,
    bias: Option<PlainTensor>,
    out: PlainTensor,
}

impl ConvTensors {
    /// Validate `inputs` and `windows` and prepare flattened views for `cubek-compose`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] if tensor ranks, channel groups, or layouts are unsupported.
    pub fn of(
        client: &Client,
        inputs: ConvolutionInputs,
        windows: &[SpatialWindow],
        dtypes: MatmulElems,
    ) -> Result<Self, Decline> {
        let (op, lhs_b, rhs_b, bias_b, out_b, in_shape, w_shape, out_shape) = match inputs {
            ConvolutionInputs::Forward {
                input,
                weight,
                bias,
                out,
            } => {
                let in_b = input.data().clone();
                let w_b = weight.data().clone();
                let in_s = in_b.shape.to_vec();
                let w_s = w_b.shape.to_vec();
                let out_s = out.shape.to_vec();
                (
                    ConvolutionOperation::Forward,
                    in_b,
                    w_b,
                    bias.map(|b| b.data().clone()),
                    out,
                    in_s,
                    w_s,
                    out_s,
                )
            }
            ConvolutionInputs::BackwardData {
                out_grad,
                weights,
                in_grad,
            } => {
                let og_b = out_grad.data().clone();
                let w_b = weights.data().clone();
                let in_s = in_grad.shape.to_vec();
                let w_s = w_b.shape.to_vec();
                let out_s = og_b.shape.to_vec();
                (
                    ConvolutionOperation::BackwardData,
                    og_b,
                    w_b,
                    None,
                    in_grad,
                    in_s,
                    w_s,
                    out_s,
                )
            }
            ConvolutionInputs::BackwardWeight {
                input,
                out_grad,
                weight_grad,
            } => {
                let in_b = input.data().clone();
                let og_b = out_grad.data().clone();
                let in_s = in_b.shape.to_vec();
                let w_s = weight_grad.shape.to_vec();
                let out_s = og_b.shape.to_vec();
                (
                    ConvolutionOperation::BackwardWeight,
                    in_b,
                    og_b,
                    None,
                    weight_grad,
                    in_s,
                    w_s,
                    out_s,
                )
            }
        };

        let transform =
            ConvTransform::new(op, &in_shape, &w_shape, &out_shape, windows).ok_or(CONV_TILED_INVALID)?;
        let (in0_len, in1_len) = transform.input_lens();
        let (out_rows, out_cols) = transform.out_rows_cols();

        let lhs = flatten_1d(lhs_b, in0_len, dtypes.lhs_global)?;
        let rhs = flatten_1d(rhs_b, in1_len, dtypes.rhs_global)?;
        let out = reshape_2d(out_b, out_rows, out_cols, dtypes.acc_global)?;
        let bias = match bias_b {
            Some(b) => Some(flatten_1d(b, out_cols, dtypes.acc_global)?),
            None => None,
        };

        Ok(Self {
            client: client.clone(),
            problem: TiledConvProblem {
                transform,
                lhs_elem: dtypes.lhs_global,
                rhs_elem: dtypes.rhs_global,
                out_elem: dtypes.acc_global,
                has_bias: bias.is_some(),
            },
            lhs,
            rhs,
            bias,
            out,
        })
    }
}

/// Launcher executing [`ConvTensors`] through `cubek-compose`.
#[derive(Debug, Clone, Copy)]
pub struct ConvLauncher {
    _kind: ConvRoutineKind,
}

impl ConvLauncher {
    /// Construct a compositional tiled convolution launcher.
    pub fn new(kind: ConvRoutineKind) -> Self {
        Self { _kind: kind }
    }

    /// Execute `tensors` on `hw` via `cubek-compose`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] if planning or launch fails.
    pub fn launch(self, hw: &Hardware, tensors: ConvTensors) -> Result<(), Decline> {
        let op = ComposedOp::<ConvTransform, ConvMicrokernelSet>::new(
            tensors.problem.composition(),
        )
        .map_err(|_| Decline::Unserved {
            why: "invalid tiled convolution composition",
        })?;
        let mut ins = vec![tensors.lhs, tensors.rhs];
        if let Some(bias) = tensors.bias {
            ins.push(bias);
        }
        op.launch(
            &tensors.client,
            hw,
            &Strategy::Heuristic,
            &GraphInputs::new(ins, vec![tensors.out]),
        )
    }
}

fn is_row_major_contiguous(binding: &TensorBinding) -> bool {
    let mut expected = 1usize;
    for (&dim, &stride) in binding.shape.iter().zip(binding.strides.iter()).rev() {
        if dim > 1 && stride != expected {
            return false;
        }
        expected = expected.saturating_mul(dim);
    }
    true
}

fn flatten_1d(
    mut binding: TensorBinding,
    len: usize,
    elem: cubecl::ir::ElemType,
) -> Result<PlainTensor, Decline> {
    if !is_row_major_contiguous(&binding) || binding.shape.iter().product::<usize>() != len {
        return Err(CONV_TILED_INVALID);
    }
    binding.shape = vec![len].into();
    binding.strides = vec![1].into();
    Ok(PlainTensor::new(binding, elem))
}

fn reshape_2d(
    mut binding: TensorBinding,
    rows: usize,
    cols: usize,
    elem: cubecl::ir::ElemType,
) -> Result<PlainTensor, Decline> {
    if !is_row_major_contiguous(&binding) || binding.shape.iter().product::<usize>() != rows * cols {
        return Err(CONV_TILED_INVALID);
    }
    binding.shape = vec![rows, cols].into();
    binding.strides = vec![cols, 1].into();
    Ok(PlainTensor::new(binding, elem))
}
