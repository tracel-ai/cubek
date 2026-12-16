//! Thin execution facades ([`Swiglu`], [`SwigluFfn`]) delegating planning and launch to
//! `cubek-compose`.

use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::Decline;
use cubecl::zspace::metadata::Metadata;
use cubecl::zspace::{Shape, Strides};
use cubek_compose::{ComposedCandidate, ComposedOp, GraphInputs, Strategy};
use cubek_std::Hardware;
use cubek_std::tensor::PlainTensor;

use crate::ffn::SwigluFfnProblem;
use crate::problem::SwigluProblem;

/// Declined when input rows are not floating-point values.
pub const SWIGLU_NON_FLOAT: Decline = Decline::Unserved {
    why: "SwiGLU operates on floating-point tensors",
};

/// Declined when a paired `[gate | up]` tensor has rank 0 or an odd trailing extent.
pub const SWIGLU_ODD_WIDTH: Decline = Decline::Unserved {
    why: "paired SwiGLU requires a trailing dimension of even width 2 * d",
};

/// Declined when an explicit output buffer's shape or dtype does not match the gated result.
pub const SWIGLU_OUTPUT_MISMATCH: Decline = Decline::Unserved {
    why: "SwiGLU output buffer must match the gated shape and input dtype",
};

/// Standalone SwiGLU operation facade (`silu(gate) ⊙ up`).
#[derive(Debug, Clone, Default)]
pub struct Swiglu {
    strategy: Strategy,
}

impl Swiglu {
    /// Create a [`Swiglu`] facade using `strategy`.
    pub fn new(strategy: Strategy) -> Self {
        Self { strategy }
    }

    /// Enumerate ranked autotune candidates for `problem` on `hw`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] if `problem` cannot be planned on `hw`.
    pub fn candidates(
        &self,
        hw: &Hardware,
        problem: &SwigluProblem,
    ) -> Result<Vec<ComposedCandidate>, Decline> {
        let op = ComposedOp::<()>::new(problem.paired_composition()).map_err(|_| {
            Decline::Unserved {
                why: "invalid SwiGLU problem dimensions",
            }
        })?;
        op.candidates(hw, &problem.paired_formats(), &self.strategy)
    }

    /// Execute paired SwiGLU over `both` (`(..., 2 * d)` laid out `[gate | up]`), allocating and
    /// returning the gated output tensor of shape `(..., d)`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] if `both` is non-float, has odd trailing width, or planning declines.
    pub fn execute(&self, client: &Client, both: PlainTensor) -> Result<TensorHandle, Decline> {
        let (rows, dim, out_shape) = validate_paired_shape(&both)?;
        let (out_handle, out_plain) =
            PlainTensor::empty_contiguous(client, Shape::from(out_shape), both.elem());
        self.execute_paired_view(client, both, out_plain, rows, dim)?;
        Ok(out_handle)
    }

    /// Execute paired SwiGLU over `both` into a caller-allocated contiguous output `out`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] if shapes/dtypes mismatch or planning declines.
    pub fn execute_into(
        &self,
        client: &Client,
        both: PlainTensor,
        out: PlainTensor,
    ) -> Result<(), Decline> {
        let (rows, dim, out_shape) = validate_paired_shape(&both)?;
        if out.shape().as_slice() != out_shape.as_slice() || out.elem() != both.elem() {
            return Err(SWIGLU_OUTPUT_MISMATCH);
        }
        self.execute_paired_view(client, both, out, rows, dim)
    }

    /// Execute split-input SwiGLU `silu(gate) ⊙ up` into `out`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] if shapes/dtypes mismatch or planning declines.
    pub fn execute_split_into(
        &self,
        client: &Client,
        gate: PlainTensor,
        up: PlainTensor,
        out: PlainTensor,
    ) -> Result<(), Decline> {
        if !matches!(gate.elem(), ElemType::Float(_)) {
            return Err(SWIGLU_NON_FLOAT);
        }
        if gate.shape() != up.shape()
            || gate.shape() != out.shape()
            || gate.elem() != up.elem()
            || gate.elem() != out.elem()
        {
            return Err(SWIGLU_OUTPUT_MISMATCH);
        }
        let shape = gate.shape();
        if shape.is_empty() {
            return Err(SWIGLU_ODD_WIDTH);
        }
        let dim = *shape.last().expect("non-empty shape");
        let rows: usize = shape[..shape.len() - 1].iter().product::<usize>().max(1);
        let problem = SwigluProblem {
            rows,
            dim,
            elem: gate.elem(),
        };
        let hw = Hardware::from_client(client);
        let op = ComposedOp::<()>::new(problem.split_composition()).map_err(|_| {
            Decline::Unserved {
                why: "invalid split SwiGLU dimensions",
            }
        })?;
        let g2 = as_2d_dense(client, gate, rows, dim);
        let u2 = as_2d_dense(client, up, rows, dim);
        let o2 = as_2d_view(out, rows, dim)?;
        op.launch(client, &hw, &self.strategy, &GraphInputs::new(vec![g2, u2], vec![o2]))
    }

    fn execute_paired_view(
        &self,
        client: &Client,
        both: PlainTensor,
        out: PlainTensor,
        rows: usize,
        dim: usize,
    ) -> Result<(), Decline> {
        let elem = both.elem();
        let hw = Hardware::from_client(client);
        let problem = SwigluProblem { rows, dim, elem };
        let op = ComposedOp::<()>::new(problem.paired_composition()).map_err(|_| {
            Decline::Unserved {
                why: "invalid paired SwiGLU dimensions",
            }
        })?;

        let both_dense = as_2d_dense(client, both, rows, 2 * dim);
        let both_3d = view_paired_3d(both_dense, rows, dim);
        let out_2d = as_2d_view(out, rows, dim)?;
        op.launch(
            client,
            &hw,
            &self.strategy,
            &GraphInputs::new(vec![both_3d], vec![out_2d]),
        )
    }
}

/// Fused SwiGLU FFN operation facade (`Contract + Map(swiglu)` + optional `Reduce(MaxAbs)` /
/// `W_down`).
#[derive(Debug, Clone, Default)]
pub struct SwigluFfn {
    strategy: Strategy,
}

impl SwigluFfn {
    /// Create a [`SwigluFfn`] facade using `strategy`.
    pub fn new(strategy: Strategy) -> Self {
        Self { strategy }
    }

    /// Execute paired gate/up projection fused with SwiGLU:
    /// `x[M, K]` @ `w_gate_up[K, 2, N]` -> `out[M, N]`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] if tensor shapes or dtypes mismatch or planning declines.
    pub fn execute_paired(
        &self,
        client: &Client,
        x: PlainTensor,
        w_gate_up: PlainTensor,
        out: PlainTensor,
    ) -> Result<(), Decline> {
        let (rows, k, hidden) = validate_paired_ffn(&x, &w_gate_up, &out)?;
        let hw = Hardware::from_client(client);
        let problem = SwigluFfnProblem {
            rows,
            k,
            hidden,
            out_dim: None,
            elem: x.elem(),
        };
        let op = ComposedOp::<()>::new(problem.paired_composition()).map_err(|_| {
            Decline::Unserved {
                why: "invalid paired SwiGLU FFN dimensions",
            }
        })?;
        op.launch(
            client,
            &hw,
            &self.strategy,
            &GraphInputs::new(vec![x, w_gate_up], vec![out]),
        )
    }

    /// Execute paired gate/up projection fused with SwiGLU plus per-row `f32` `amax[M]`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] if tensor shapes or dtypes mismatch or planning declines.
    pub fn execute_paired_with_row_amax(
        &self,
        client: &Client,
        x: PlainTensor,
        w_gate_up: PlainTensor,
        out: PlainTensor,
        row_amax: PlainTensor,
    ) -> Result<(), Decline> {
        let (rows, k, hidden) = validate_paired_ffn(&x, &w_gate_up, &out)?;
        if row_amax.shape().as_slice() != [rows]
            || row_amax.elem() != ElemType::Float(FloatKind::F32)
        {
            return Err(SWIGLU_OUTPUT_MISMATCH);
        }
        let hw = Hardware::from_client(client);
        let problem = SwigluFfnProblem {
            rows,
            k,
            hidden,
            out_dim: None,
            elem: x.elem(),
        };
        let op = ComposedOp::<()>::new(problem.paired_with_row_amax_composition()).map_err(|_| {
            Decline::Unserved {
                why: "invalid paired SwiGLU FFN + amax dimensions",
            }
        })?;
        op.launch(
            client,
            &hw,
            &self.strategy,
            &GraphInputs::new(vec![x, w_gate_up], vec![out, row_amax]),
        )
    }

    /// Execute full 3-projection SwiGLU FFN:
    /// `out[M, O] = (silu(x[M, K] @ w_gate[K, N]) * (x[M, K] @ w_up[K, N])) @ w_down[N, O]`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] if tensor shapes or dtypes mismatch or planning declines.
    pub fn execute_full(
        &self,
        client: &Client,
        x: PlainTensor,
        w_gate: PlainTensor,
        w_up: PlainTensor,
        w_down: PlainTensor,
        out: PlainTensor,
    ) -> Result<(), Decline> {
        if x.shape().len() != 2
            || w_gate.shape().len() != 2
            || w_up.shape().len() != 2
            || w_down.shape().len() != 2
            || out.shape().len() != 2
        {
            return Err(SWIGLU_OUTPUT_MISMATCH);
        }
        let (rows, k) = (x.shape()[0], x.shape()[1]);
        let hidden = w_gate.shape()[1];
        let out_dim = w_down.shape()[1];
        if w_gate.shape()[0] != k
            || w_up.shape().as_slice() != [k, hidden]
            || w_down.shape()[0] != hidden
            || out.shape().as_slice() != [rows, out_dim]
        {
            return Err(SWIGLU_OUTPUT_MISMATCH);
        }
        let hw = Hardware::from_client(client);
        let problem = SwigluFfnProblem {
            rows,
            k,
            hidden,
            out_dim: Some(out_dim),
            elem: x.elem(),
        };
        let op = ComposedOp::<()>::new(problem.full_ffn_composition()).map_err(|_| {
            Decline::Unserved {
                why: "invalid full SwiGLU FFN dimensions",
            }
        })?;
        op.launch(
            client,
            &hw,
            &self.strategy,
            &GraphInputs::new(vec![x, w_gate, w_up, w_down], vec![out]),
        )
    }
}

fn validate_paired_shape(both: &PlainTensor) -> Result<(usize, usize, Vec<usize>), Decline> {
    if !matches!(both.elem(), ElemType::Float(_)) {
        return Err(SWIGLU_NON_FLOAT);
    }
    let shape = both.shape();
    if shape.is_empty() {
        return Err(SWIGLU_ODD_WIDTH);
    }
    let last = *shape.last().expect("checked non-empty");
    if last == 0 || !last.is_multiple_of(2) {
        return Err(SWIGLU_ODD_WIDTH);
    }
    let dim = last / 2;
    let rows: usize = shape[..shape.len() - 1].iter().product::<usize>().max(1);
    let mut out_shape = shape.to_vec();
    *out_shape.last_mut().expect("checked non-empty") = dim;
    Ok((rows, dim, out_shape))
}

fn validate_paired_ffn(
    x: &PlainTensor,
    w_gate_up: &PlainTensor,
    out: &PlainTensor,
) -> Result<(usize, usize, usize), Decline> {
    if !matches!(x.elem(), ElemType::Float(_)) {
        return Err(SWIGLU_NON_FLOAT);
    }
    if x.shape().len() != 2 || w_gate_up.shape().len() != 3 || out.shape().len() != 2 {
        return Err(SWIGLU_OUTPUT_MISMATCH);
    }
    let (rows, k) = (x.shape()[0], x.shape()[1]);
    let (wk, s, hidden) = (w_gate_up.shape()[0], w_gate_up.shape()[1], w_gate_up.shape()[2]);
    if wk != k || s != 2 || out.shape().as_slice() != [rows, hidden] {
        return Err(SWIGLU_OUTPUT_MISMATCH);
    }
    Ok((rows, k, hidden))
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

fn as_2d_view(tensor: PlainTensor, rows: usize, cols: usize) -> Result<PlainTensor, Decline> {
    if !tensor.is_dense() {
        return Err(SWIGLU_OUTPUT_MISMATCH);
    }
    Ok(tensor.viewed(Metadata::new(
        Shape::from(vec![rows, cols]),
        Strides::from(vec![cols, 1]),
    )))
}

fn view_paired_3d(dense_2d: PlainTensor, rows: usize, dim: usize) -> PlainTensor {
    dense_2d.viewed(Metadata::new(
        Shape::from(vec![rows, 2, dim]),
        Strides::from(vec![2 * dim, dim, 1]),
    ))
}
