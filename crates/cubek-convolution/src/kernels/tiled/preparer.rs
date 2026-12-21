use crate::kernels::tiled::{
    ConvLaunch, ConvProblem, ConvRoutine, ConvTensors, CubeStagedConvBlueprint,
    CubeStagedConvPrepared, CubeStagedConvRoutine, CubeStagedConvSettings, CubeStagedConvTuneKey,
};
use cubecl::tile::launch::Decline;
use cubek_std::Hardware;
use cubek_std::microkernel::KernelEstimate;
use cubek_std::routine::RoutineCandidate;

/// Prepares, keeps and launches the cube staged routine at one setting on one device. Clones share
/// the launches it prepared, each problem prepared once.
///
/// # Assumptions
///
/// Every launch and every prepared launch of one preparer and its clones is on one client: the
/// first launch settles the launcher the others share.
#[derive(Debug, Clone)]
pub struct CubeStagedConvPreparer {
    candidate: RoutineCandidate<CubeStagedConvRoutine>,
}

impl CubeStagedConvPreparer {
    /// `settings` on `hw`, having prepared nothing yet.
    pub fn new(settings: CubeStagedConvSettings, hw: &Hardware) -> Self {
        Self {
            candidate: RoutineCandidate::new(CubeStagedConvRoutine, settings, hw),
        }
    }

    /// One preparer for every setting the routine lists on `hw`, the first of them the base.
    pub fn list(hw: &Hardware) -> Vec<Self> {
        RoutineCandidate::list(CubeStagedConvRoutine, hw)
            .into_iter()
            .map(|candidate| Self { candidate })
            .collect()
    }

    /// The settings this preparer launches.
    pub fn settings(&self) -> &CubeStagedConvSettings {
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
    ) -> Result<ConvLaunch<CubeStagedConvBlueprint>, Decline> {
        tensors.refused_before_copy(|problem| {
            let problem = CubeStagedConvRoutine::flatten_problem(problem.clone(), self.settings());
            self.candidate.prepare(&problem).map(drop)
        })?;
        let problem = CubeStagedConvRoutine::flatten_problem(tensors.problem(), self.settings());
        let (blueprint, grid) = self.candidate.prepare(&problem)?;
        CubeStagedConvRoutine::bind_prepared(&problem, tensors, (blueprint, &grid))
    }

    /// The convolution `tensors` state, launched at these settings.
    ///
    /// # Errors
    ///
    /// Why the device cannot run it at these settings.
    pub fn launch(&self, tensors: ConvTensors) -> Result<(), Decline> {
        self.prepare_launch(tensors)
            .map(CubeStagedConvRoutine::dispatch)
    }

    /// Whether the device runs `tensors` at these settings: prepared and bound, nothing launched.
    ///
    /// # Errors
    ///
    /// Why the device cannot run it at these settings.
    pub fn serves(&self, tensors: &ConvTensors) -> Result<(), Decline> {
        self.prepare_launch(tensors.clone()).map(drop)
    }

    /// The launch prepared for the problem `key` describes, or `None` where the routine declines
    /// it.
    pub fn prepare_keyed(&self, key: &CubeStagedConvTuneKey) -> Option<CubeStagedConvPrepared> {
        let problem = self.keyed_problem(key);
        let (blueprint, cube_dim) = self.candidate.launch_of(&problem)?;
        Some(CubeStagedConvPrepared::new(&problem, blueprint, cube_dim))
    }

    /// The estimate of the launch prepared for the problem `key` describes, or `None` where the
    /// routine declines it.
    pub fn estimate_keyed(&self, key: &CubeStagedConvTuneKey) -> Option<KernelEstimate> {
        let problem = self.keyed_problem(key);
        self.candidate.estimate(&problem)
    }
}

impl CubeStagedConvPreparer {
    /// The problem `key` describes, flattened as these settings run it.
    fn keyed_problem(&self, key: &CubeStagedConvTuneKey) -> ConvProblem {
        CubeStagedConvRoutine::flatten_problem(ConvProblem::from(key), self.settings())
    }
}
