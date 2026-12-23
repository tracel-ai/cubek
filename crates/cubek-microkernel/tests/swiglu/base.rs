//! Host reference for gated region SwiGLU microkernel tests.

use crate::launch::RowBatch;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::zspace::shape;
use cubek_test_utils::{HostData, HostDataVec};

pub const F16: ElemType = ElemType::Float(FloatKind::F16);
pub const F32: ElemType = ElemType::Float(FloatKind::F32);

/// Host SwiGLU reference over `[rows, 2, dim]` rows laid out `[gate | up]`.
pub struct HostSwiglu {
    pub input: Vec<f32>,
    batch: RowBatch,
}

impl HostSwiglu {
    pub fn new(batch: RowBatch) -> Self {
        let RowBatch { rows, dim } = batch;
        let input = RowBatch::eighths(rows * 2 * dim);
        Self { input, batch }
    }

    /// `silu(gate) · up`, `[rows, dim]`.
    pub fn out(&self) -> HostData {
        let RowBatch { rows, dim } = self.batch;
        let out = (0..rows * dim)
            .map(|idx| {
                let (r, d) = (idx / dim, idx % dim);
                let gate = self.input[r * 2 * dim + d];
                let up = self.input[r * 2 * dim + dim + d];
                gate / (1.0 + (-gate).exp()) * up
            })
            .collect();
        HostData::row_major(HostDataVec::F32(out), shape![rows, dim])
    }
}
