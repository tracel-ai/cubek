//! Thin execution facade ([`Attention`]) delegating attention planning and launch to `cubek-compose`.

use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::launch::Decline;
use cubecl::zspace::metadata::Metadata;
use cubecl::zspace::{Shape, Strides};
use cubek_compose::{ComposedCandidate, ComposedOp, GraphInputs, Strategy};
use cubek_std::Hardware;
use cubek_std::tensor::PlainTensor;

use crate::problem::AttentionProblem;
use crate::scoring::AttentionScoring;

/// Declined when attention tensors are non-float or have incompatible `[B, H, S, D]` shapes.
pub const ATTENTION_SHAPE_MISMATCH: Decline = Decline::Unserved {
    why: "attention requires matching 4-D [B, H, S, D] floating-point tensors with H_q divisible by H_kv",
};

/// Validated 4-D `[B, H, S, D]` tensor inputs and output for [`Attention`].
#[derive(Debug, Clone)]
pub struct AttentionTensors {
    pub query: PlainTensor,
    pub key: PlainTensor,
    pub value: PlainTensor,
    pub out: PlainTensor,
    pub logsumexp: Option<PlainTensor>,
}

/// Compositional FlashAttention facade (`out = softmax(Q @ K^T * scale + mask) @ V`).
#[derive(Debug, Clone, Default)]
pub struct Attention {
    strategy: Strategy,
}

impl Attention {
    /// Create an [`Attention`] facade using `strategy`.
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
        problem: &AttentionProblem,
    ) -> Result<Vec<ComposedCandidate>, Decline> {
        let op = ComposedOp::<()>::new(problem.composition()).map_err(|_| Decline::Unserved {
            why: "invalid attention problem dimensions",
        })?;
        op.candidates(hw, &problem.formats(), &self.strategy)
    }

    /// Execute attention over 4-D `[B, H, S, D]` tensors with `scoring`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] if shapes/dtypes are incompatible or planning fails.
    pub fn execute(
        &self,
        client: &Client,
        tensors: AttentionTensors,
        scoring: AttentionScoring,
    ) -> Result<(), Decline> {
        let problem = validate_tensors(&tensors, scoring)?;
        let hw = Hardware::from_client(client);
        let op = ComposedOp::<()>::new(problem.composition()).map_err(|_| Decline::Unserved {
            why: "invalid attention problem dimensions",
        })?;

        let q5 = view_5d(
            client,
            tensors.query,
            [
                problem.batch,
                problem.kv_heads,
                problem.group_size,
                problem.q_len,
                problem.head_dim,
            ],
        );
        let k4 = as_dense(client, tensors.key);
        let v4 = as_dense(client, tensors.value);
        let out5 = view_5d_out(
            tensors.out,
            [
                problem.batch,
                problem.kv_heads,
                problem.group_size,
                problem.q_len,
                problem.value_dim,
            ],
        )?;

        let outputs = if let Some(lse) = tensors.logsumexp {
            let lse4 = view_4d_out(
                lse,
                [
                    problem.batch,
                    problem.kv_heads,
                    problem.group_size,
                    problem.q_len,
                ],
            )?;
            vec![lse4, out5]
        } else {
            vec![out5]
        };

        op.launch(
            client,
            &hw,
            &self.strategy,
            &GraphInputs::new(vec![q5, k4, v4], outputs),
        )
    }
}

fn validate_tensors(
    t: &AttentionTensors,
    scoring: AttentionScoring,
) -> Result<AttentionProblem, Decline> {
    let elem = t.query.elem();
    if !matches!(elem, ElemType::Float(_)) || t.key.elem() != elem || t.value.elem() != elem || t.out.elem() != elem {
        return Err(ATTENTION_SHAPE_MISMATCH);
    }
    let qs = t.query.shape();
    let ks = t.key.shape();
    let vs = t.value.shape();
    let os = t.out.shape();
    if qs.len() != 4 || ks.len() != 4 || vs.len() != 4 || os.len() != 4 {
        return Err(ATTENTION_SHAPE_MISMATCH);
    }
    let (batch, q_heads, q_len, head_dim) = (qs[0], qs[1], qs[2], qs[3]);
    let (kb, kv_heads, kv_len, kd) = (ks[0], ks[1], ks[2], ks[3]);
    let (vb, vh, v_len, value_dim) = (vs[0], vs[1], vs[2], vs[3]);
    if batch == 0
        || kv_heads == 0
        || q_len == 0
        || kv_len == 0
        || head_dim == 0
        || value_dim == 0
        || kb != batch
        || vb != batch
        || vh != kv_heads
        || v_len != kv_len
        || kd != head_dim
        || !q_heads.is_multiple_of(kv_heads)
        || os.as_slice() != [batch, q_heads, q_len, value_dim]
    {
        return Err(ATTENTION_SHAPE_MISMATCH);
    }
    let emit_logsumexp = if let Some(lse) = &t.logsumexp {
        if lse.elem() != ElemType::Float(FloatKind::F32)
            || lse.shape().as_slice() != [batch, q_heads, q_len]
        {
            return Err(ATTENTION_SHAPE_MISMATCH);
        }
        true
    } else {
        false
    };

    Ok(AttentionProblem {
        batch,
        kv_heads,
        group_size: q_heads / kv_heads,
        q_len,
        kv_len,
        head_dim,
        value_dim,
        elem,
        scoring,
        emit_logsumexp,
    })
}

fn as_dense(client: &Client, tensor: PlainTensor) -> PlainTensor {
    if tensor.is_dense() {
        tensor
    } else {
        tensor.make_contiguous(client)
    }
}

fn view_5d(client: &Client, tensor: PlainTensor, dims: [usize; 5]) -> PlainTensor {
    let dense = as_dense(client, tensor);
    let strides = row_strides(&dims);
    dense.viewed(Metadata::new(Shape::from(dims.to_vec()), Strides::from(strides)))
}

fn view_5d_out(tensor: PlainTensor, dims: [usize; 5]) -> Result<PlainTensor, Decline> {
    if !tensor.is_dense() {
        return Err(ATTENTION_SHAPE_MISMATCH);
    }
    let strides = row_strides(&dims);
    Ok(tensor.viewed(Metadata::new(Shape::from(dims.to_vec()), Strides::from(strides))))
}

fn view_4d_out(tensor: PlainTensor, dims: [usize; 4]) -> Result<PlainTensor, Decline> {
    if !tensor.is_dense() {
        return Err(ATTENTION_SHAPE_MISMATCH);
    }
    let strides = row_strides(&dims);
    Ok(tensor.viewed(Metadata::new(Shape::from(dims.to_vec()), Strides::from(strides))))
}

fn row_strides(dims: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; dims.len()];
    let mut acc = 1usize;
    for i in (0..dims.len()).rev() {
        strides[i] = acc;
        acc *= dims[i];
    }
    strides
}
