//! What a norm of `input + residual` states past the plain norm.

use cubek_compose::problem::MapOp;
use cubek_compose::{Composable, CompositionRecorder};
use cubek_microkernel::row_reduce::{B, D, R};
use cubek_std::operand::TensorId;
use cubek_std::tensor::Placement;

use crate::kernels::RmsNormRoutineProblem;

/// The norm of `input + residual`, the residual and the sum, where written, plain tensors of the
/// input's shape and element.
pub struct RmsNormResidualProblem<'a> {
    pub norm: &'a RmsNormRoutineProblem,
    pub residual: Placement,
    pub sum: Option<Placement>,
}

impl RmsNormResidualProblem<'_> {
    pub fn record_sum(&self, input: TensorId, recorder: &mut CompositionRecorder) -> TensorId {
        let residual = recorder.input(&[B, R, D]);
        let sum = recorder.map(MapOp::Add, &[input, residual]);
        recorder.bind_placed(residual, self.norm.element, self.residual);
        if let Some(placement) = self.sum {
            recorder
                .output(sum)
                .bind_placed(sum, self.norm.element, placement);
        }
        sum
    }
}

impl Composable for RmsNormResidualProblem<'_> {
    #[inline]
    fn describe(&self, recorder: &mut CompositionRecorder) {
        self.norm.describe_rows(Some(self), false, recorder);
    }
}
