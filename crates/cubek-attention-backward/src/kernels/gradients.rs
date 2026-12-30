//! What a backward pass computes, and the temporary `f32` atomic sum buffers used by
//! heads-apart and hypercube strategies.

use crate::kernels::{AttentionBackwardProblem, AttentionBackwardTensors};
use cubecl::std::tensor::TensorHandle;
use cubek_std::tensor::PlainTensor;

/// The gradients a backward pass computes, each shaped as its input.
#[derive(Debug, Clone)]
pub struct AttentionBackwardGradients {
    /// `[b, h, q, d]`.
    pub query: TensorHandle,
    /// `[b, kv, s, d]`.
    pub key: TensorHandle,
    /// `[b, kv, s, dv]`.
    pub value: TensorHandle,
}

/// The keys' and values' gradients, summed in `f32` by every cube of a group, each holding fewer
/// heads than the group's: what a walk owned by the keys with its heads apart adds into.
#[derive(Debug, Clone)]
pub struct KeyGradientSums {
    pub(crate) key: PlainTensor,
    pub(crate) value: PlainTensor,
}

impl KeyGradientSums {
    /// Allocates both key and value gradient sum buffers filled with zeros.
    pub(crate) fn zeros(tensors: &AttentionBackwardTensors) -> Self {
        let problem = tensors.problem();
        let sum = |width: usize| {
            PlainTensor::from_handle(TensorHandle::zeros(
                tensors.client(),
                [problem.batch, problem.num_kv_heads, problem.seq_kv, width],
                AttentionBackwardProblem::SUM,
            ))
        };
        Self {
            key: sum(problem.head_dim),
            value: sum(problem.val_dim),
        }
    }
}

/// The queries' gradient, summed in `f32` by every cube that owns keys those queries see: what
/// hypercube walks add into.
#[derive(Debug, Clone)]
pub struct QueryGradientSum(pub(crate) PlainTensor);

impl QueryGradientSum {
    /// Allocates the query gradient sum buffer filled with zeros.
    pub(crate) fn zeros(tensors: &AttentionBackwardTensors) -> Self {
        let problem = tensors.problem();
        Self(PlainTensor::from_handle(TensorHandle::zeros(
            tensors.client(),
            [
                problem.batch,
                problem.num_kv_heads * problem.group,
                problem.seq_q,
                problem.head_dim,
            ],
            AttentionBackwardProblem::SUM,
        )))
    }
}
