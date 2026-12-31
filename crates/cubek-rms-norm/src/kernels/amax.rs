//! What a norm whose amax is raised states past the plain norm.

use cubek_compose::{Composable, CompositionRecorder};

use crate::kernels::RmsNormRoutineProblem;
use crate::kernels::residual::RmsNormResidualProblem;

/// A norm, of `input + residual` where held, whose output's largest finite magnitude is raised into
/// a word.
pub struct RmsNormAmaxProblem<'a> {
    pub norm: &'a RmsNormRoutineProblem,
    pub residual: Option<RmsNormResidualProblem<'a>>,
}

impl Composable for RmsNormAmaxProblem<'_> {
    #[inline]
    fn describe(&self, recorder: &mut CompositionRecorder) {
        self.norm
            .describe_rows(self.residual.as_ref(), true, recorder);
    }
}
