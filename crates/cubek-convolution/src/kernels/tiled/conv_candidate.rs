use crate::kernels::tiled::{
    ConvPrepared, ConvPreparer, ConvRoutineSettings, ConvTensors, CubeStagedConvRoutine,
    CubeStagedConvTuneKey, PlaneWindowConvRoutine,
};
use cubecl::tile::launch::Decline;
use cubek_std::Hardware;
use cubek_std::microkernel::KernelEstimate;

/// One setting of one routine, for the device it was listed on: what a caller that measures the
/// routines against each other identifies a candidate by, and launches again once it is found
/// fastest.
///
/// # Assumptions
///
/// Every launch of one candidate and its clones is on one client of the device it was listed for.
///
/// # Guarantees
///
/// Clones share the launches the candidate prepared, each problem prepared once.
#[derive(Debug, Clone)]
pub struct ConvCandidate {
    preparer: ConvCandidateDispatch,
}

#[derive(Debug, Clone)]
enum ConvCandidateDispatch {
    CubeStaged(ConvPreparer<CubeStagedConvRoutine>),
    PlaneWindow(ConvPreparer<PlaneWindowConvRoutine>),
}

impl ConvCandidate {
    /// Every setting of every routine on `hw`: the cube staged ones, its base first, then the
    /// plane window ones, which need no matrix instruction.
    ///
    /// # Guarantees
    ///
    /// The same settings in the same order for the same `hw`, so a set raced over them checksums
    /// alike.
    pub fn list(hw: &Hardware) -> Vec<Self> {
        let staged = ConvPreparer::list(CubeStagedConvRoutine, hw)
            .into_iter()
            .map(ConvCandidateDispatch::CubeStaged);
        let window = ConvPreparer::list(PlaneWindowConvRoutine, hw)
            .into_iter()
            .map(ConvCandidateDispatch::PlaneWindow);
        staged
            .chain(window)
            .map(|preparer| Self { preparer })
            .collect()
    }

    /// The settings this candidate launches, which name it.
    pub fn settings(&self) -> ConvRoutineSettings {
        match &self.preparer {
            ConvCandidateDispatch::CubeStaged(preparer) => {
                ConvRoutineSettings::CubeStaged(*preparer.settings())
            }
            ConvCandidateDispatch::PlaneWindow(preparer) => {
                ConvRoutineSettings::PlaneWindow(*preparer.settings())
            }
        }
    }

    /// The convolution `tensors` state, at this candidate's settings.
    ///
    /// # Errors
    ///
    /// Why the device cannot run it at these settings, before anything launches.
    pub fn launch(&self, tensors: ConvTensors) -> Result<(), Decline> {
        match &self.preparer {
            ConvCandidateDispatch::CubeStaged(preparer) => preparer.launch(tensors),
            ConvCandidateDispatch::PlaneWindow(preparer) => preparer.launch(tensors),
        }
    }

    /// Whether the device runs `tensors` at these settings: prepared and bound, nothing launched.
    ///
    /// # Errors
    ///
    /// Why the device cannot run it at these settings.
    pub fn serves(&self, tensors: &ConvTensors) -> Result<(), Decline> {
        match &self.preparer {
            ConvCandidateDispatch::CubeStaged(preparer) => preparer.serves(tensors),
            ConvCandidateDispatch::PlaneWindow(preparer) => preparer.serves(tensors),
        }
    }

    /// What the launch prepared for the problem `key` describes compiles, or `None` where the
    /// routine declines it.
    pub fn prepared(&self, key: &CubeStagedConvTuneKey) -> Option<ConvPrepared> {
        match &self.preparer {
            ConvCandidateDispatch::CubeStaged(preparer) => preparer
                .prepare_keyed(key)
                .map(|(_, blueprint, cube_dim)| ConvPrepared::cube_staged(blueprint, cube_dim)),
            ConvCandidateDispatch::PlaneWindow(preparer) => preparer
                .prepare_keyed(key)
                .map(|(_, blueprint, cube_dim)| ConvPrepared::plane_window(blueprint, cube_dim)),
        }
    }

    /// The estimate of the launch prepared for the problem `key` describes, or `None` where the
    /// routine declines it.
    pub fn estimate(&self, key: &CubeStagedConvTuneKey) -> Option<KernelEstimate> {
        match &self.preparer {
            ConvCandidateDispatch::CubeStaged(preparer) => preparer.estimate_keyed(key),
            ConvCandidateDispatch::PlaneWindow(preparer) => preparer.estimate_keyed(key),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::benchmarks::{Conv2dElement, Conv2dProblem};
    use crate::kernels::tiled::ConvProblem;
    use crate::kernels::tiled::routines::test_support::{dense, nvidia};

    #[test]
    fn an_f32_problem_without_f32_instructions_is_estimated_by_the_plane_window_alone() {
        let hw = nvidia();
        let problem = Conv2dProblem {
            element: Conv2dElement::F32,
            ..dense()
        };
        let key = CubeStagedConvTuneKey::of_problem(&ConvProblem::from(&problem), &hw);
        let estimated: Vec<_> = ConvCandidate::list(&hw)
            .iter()
            .filter(|candidate| candidate.estimate(&key).is_some())
            .map(ConvCandidate::settings)
            .collect();
        assert!(!estimated.is_empty());
        for settings in estimated {
            assert!(
                matches!(settings, ConvRoutineSettings::PlaneWindow(_)),
                "{settings}"
            );
        }
    }
}
