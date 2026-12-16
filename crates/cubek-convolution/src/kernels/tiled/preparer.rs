use crate::kernels::tiled::{
    ConvLaunch, ConvProblem, ConvRoutine, ConvTensors, CubeStagedConvTuneKey,
};
use cubecl::CubeDim;
use cubecl::tile::launch::Decline;
use cubek_std::Hardware;
use cubek_std::microkernel::KernelEstimate;
use cubek_std::routine::RoutineCandidate;

/// Prepares, keeps and launches one routine at one setting on one device. Clones share the
/// launches it prepared, each problem prepared once.
///
/// # Assumptions
///
/// Every launch and every prepared launch of one preparer and its clones is on one client: the
/// first launch settles the launcher the others share.
#[derive(Debug, Clone)]
pub struct ConvPreparer<R: ConvRoutine> {
    candidate: RoutineCandidate<R>,
}

impl<R: ConvRoutine + Copy> ConvPreparer<R> {
    /// `routine` at `settings` on `hw`, having prepared nothing yet.
    pub fn new(routine: R, settings: R::Settings, hw: &Hardware) -> Self {
        Self {
            candidate: RoutineCandidate::new(routine, settings, hw),
        }
    }

    /// One preparer for every setting `routine` lists on `hw`, its default first.
    pub fn list(routine: R, hw: &Hardware) -> Vec<Self> {
        RoutineCandidate::list(routine, hw)
            .into_iter()
            .map(|candidate| Self { candidate })
            .collect()
    }

    /// The settings this preparer launches.
    pub fn settings(&self) -> &R::Settings {
        self.candidate.settings()
    }

    /// The convolution `tensors` state, prepared at these settings and bound, nothing launched.
    ///
    /// # Errors
    ///
    /// Why the device cannot run it at these settings.
    pub fn prepare_launch(
        &self,
        tensors: ConvTensors,
    ) -> Result<ConvLaunch<R::Blueprint>, Decline> {
        let problem = R::flatten_problem(tensors.problem(), self.settings());
        let (blueprint, grid) = self.candidate.prepare(&problem)?;
        R::bind_prepared(&problem, tensors, (blueprint, &grid))
    }

    /// The convolution `tensors` state, launched at these settings.
    ///
    /// # Errors
    ///
    /// Why the device cannot run it at these settings.
    pub fn launch(&self, tensors: ConvTensors) -> Result<(), Decline> {
        self.prepare_launch(tensors).map(R::dispatch)
    }

    /// Whether the device runs `tensors` at these settings: prepared and bound, nothing launched.
    ///
    /// # Errors
    ///
    /// Why the device cannot run it at these settings.
    pub fn serves(&self, tensors: &ConvTensors) -> Result<(), Decline> {
        self.prepare_launch(tensors.clone()).map(drop)
    }

    /// The problem `key` describes, flattened as these settings run it, with the blueprint and the
    /// cube prepared for it, or `None` where the routine declines it.
    pub fn prepare_keyed(
        &self,
        key: &CubeStagedConvTuneKey,
    ) -> Option<(ConvProblem, R::Blueprint, CubeDim)> {
        let problem = self.keyed_problem(key);
        let (blueprint, cube_dim) = self.candidate.launch_of(&problem)?;
        Some((problem, blueprint, cube_dim))
    }

    /// The estimate of the launch prepared for the problem `key` describes, or `None` where the
    /// routine declines it.
    pub fn estimate_keyed(&self, key: &CubeStagedConvTuneKey) -> Option<KernelEstimate> {
        let problem = self.keyed_problem(key);
        self.candidate.estimate(&problem)
    }
}

impl<R: ConvRoutine> ConvPreparer<R> {
    /// The problem `key` describes, flattened as these settings run it.
    fn keyed_problem(&self, key: &CubeStagedConvTuneKey) -> ConvProblem {
        R::flatten_problem(ConvProblem::from(key), self.candidate.settings())
    }
}
