//! Thin execution facade ([`AttentionBackward`]) delegating gradient computation to `cubek-compose`.

use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::launch::Decline;
use cubek_attention::AttentionScoring;
use cubek_compose::{ComposedOp, GraphInputs, Strategy};
use cubek_std::Hardware;
use cubek_std::tensor::PlainTensor;

use crate::problem::AttentionBackwardProblem;

/// Declined when backward tensor shapes or dtypes are incompatible.
pub const ATTENTION_BACKWARD_SHAPE_MISMATCH: Decline = Decline::Unserved {
    why: "attention backward requires matching 4-D float tensors and 3-D f32 logsumexp",
};

/// Forward inputs and output gradient passed to [`AttentionBackward::execute`].
#[derive(Debug, Clone)]
pub struct AttentionBackwardTensors {
    pub query: PlainTensor,
    pub key: PlainTensor,
    pub value: PlainTensor,
    pub out: PlainTensor,
    pub out_grad: PlainTensor,
    pub logsumexp: PlainTensor,
}

/// Output gradient buffers written by [`AttentionBackward::execute`].
#[derive(Debug, Clone)]
pub struct AttentionBackwardGradients {
    pub query_grad: PlainTensor,
    pub key_grad: PlainTensor,
    pub value_grad: PlainTensor,
}

/// Compositional FlashAttention backward facade.
#[derive(Debug, Clone, Default)]
pub struct AttentionBackward {
    strategy: Strategy,
}

impl AttentionBackward {
    /// Create an [`AttentionBackward`] facade using `strategy`.
    pub fn new(strategy: Strategy) -> Self {
        Self { strategy }
    }

    /// Execute FlashAttention backward, writing `(query_grad, key_grad, value_grad)`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] if tensor shapes/dtypes are incompatible or planning fails.
    pub fn execute(
        &self,
        client: &Client,
        tensors: AttentionBackwardTensors,
        grads: AttentionBackwardGradients,
        scoring: AttentionScoring,
    ) -> Result<(), Decline> {
        let problem = validate(&tensors, &grads, scoring)?;
        let hw = Hardware::from_client(client);
        let op = ComposedOp::<()>::new(problem.composition()).map_err(|_| Decline::Unserved {
            why: "invalid attention backward composition",
        })?;
        op.launch(
            client,
            &hw,
            &self.strategy,
            &GraphInputs::new(
                vec![
                    tensors.query,
                    tensors.key,
                    tensors.value,
                    tensors.out,
                    tensors.out_grad,
                    tensors.logsumexp,
                ],
                vec![grads.query_grad, grads.key_grad, grads.value_grad],
            ),
        )
    }
}

fn validate(
    t: &AttentionBackwardTensors,
    g: &AttentionBackwardGradients,
    scoring: AttentionScoring,
) -> Result<AttentionBackwardProblem, Decline> {
    let elem = t.query.elem();
    if !matches!(elem, ElemType::Float(_))
        || t.key.elem() != elem
        || t.value.elem() != elem
        || t.out.elem() != elem
        || t.out_grad.elem() != elem
        || t.logsumexp.elem() != ElemType::Float(FloatKind::F32)
        || g.query_grad.elem() != elem
        || g.key_grad.elem() != elem
        || g.value_grad.elem() != elem
    {
        return Err(ATTENTION_BACKWARD_SHAPE_MISMATCH);
    }

    let qs = t.query.shape();
    let ks = t.key.shape();
    let vs = t.value.shape();
    if qs.len() != 4 || ks.len() != 4 || vs.len() != 4 {
        return Err(ATTENTION_BACKWARD_SHAPE_MISMATCH);
    }
    let (batch, heads, q_len, head_dim) = (qs[0], qs[1], qs[2], qs[3]);
    let (kv_len, value_dim) = (ks[2], vs[3]);
    if ks.as_slice() != [batch, heads, kv_len, head_dim]
        || vs.as_slice() != [batch, heads, kv_len, value_dim]
        || t.out.shape().as_slice() != [batch, heads, q_len, value_dim]
        || t.out_grad.shape().as_slice() != [batch, heads, q_len, value_dim]
        || t.logsumexp.shape().as_slice() != [batch, heads, q_len]
        || g.query_grad.shape().as_slice() != [batch, heads, q_len, head_dim]
        || g.key_grad.shape().as_slice() != [batch, heads, kv_len, head_dim]
        || g.value_grad.shape().as_slice() != [batch, heads, kv_len, value_dim]
    {
        return Err(ATTENTION_BACKWARD_SHAPE_MISMATCH);
    }

    Ok(AttentionBackwardProblem {
        batch,
        heads,
        q_len,
        kv_len,
        head_dim,
        value_dim,
        elem,
        scoring,
    })
}
