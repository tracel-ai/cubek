use crate::kernels::tiled::{
    ConvBinding, ConvProblem, ConvTensors, CubeStagedConvPrepared, CubeStagedConvSettings,
    CubeStagedConvTuneKey, execute_conv_launch, routines::CubeStagedConvSettingsLister,
};
use cubecl::tile::launch::Decline;
use cubek_compose::settings::ScopeSettings;
use cubek_compose::{PreparedLaunch, WorkspacePolicy};
use cubek_std::Hardware;
use cubek_std::microkernel::KernelEstimate;
use cubek_std::routine::EstimatedProblem;

/// Prepares, keeps and launches the cube staged routine at one setting on one device. Clones share
/// the launches it prepared through `cubek-compose`'s structural planner cache.
///
/// # Assumptions
///
/// Every launch and every prepared launch of one preparer and its clones is on one client: the
/// first launch settles the launcher the others share.
#[derive(Debug, Clone)]
pub struct CubeStagedConvPreparer {
    settings: CubeStagedConvSettings,
    scope_settings: ScopeSettings,
    hw: Hardware,
}

impl CubeStagedConvPreparer {
    /// `settings` on `hw`, having prepared nothing yet.
    pub fn new(settings: CubeStagedConvSettings, hw: &Hardware) -> Self {
        Self {
            settings,
            scope_settings: settings.to_scope_settings(),
            hw: hw.clone(),
        }
    }

    /// One preparer for every setting the routine lists on `hw`, the first of them the base.
    pub fn list(hw: &Hardware) -> Vec<Self> {
        CubeStagedConvSettingsLister::on(hw)
            .map(|lister| lister.list())
            .unwrap_or_default()
            .into_iter()
            .map(|settings| Self::new(settings, hw))
            .collect()
    }

    /// The settings this preparer launches.
    pub fn settings(&self) -> &CubeStagedConvSettings {
        &self.settings
    }

    /// The convolution `tensors` state, launched at these settings.
    ///
    /// # Errors
    ///
    /// Why the device cannot run it at these settings.
    pub fn launch(&self, tensors: ConvTensors) -> Result<(), Decline> {
        let problem = tensors.problem().with_flatten(self.settings.flatten);
        let prepared =
            PreparedLaunch::prepare_composable(&self.hw, &problem, &self.scope_settings)?;
        execute_conv_launch(&prepared, &problem, tensors)
    }

    /// Whether the device runs `tensors` at these settings: prepared and bound, nothing launched.
    ///
    /// # Errors
    ///
    /// Why the device cannot run it at these settings.
    pub fn serves(&self, tensors: &ConvTensors) -> Result<(), Decline> {
        let problem = tensors.problem().with_flatten(self.settings.flatten);
        let prepared =
            PreparedLaunch::prepare_composable(&self.hw, &problem, &self.scope_settings)?;
        let operands = tensors.clone().into_operands();
        let launcher = prepared.launcher(&operands.client)?;
        ConvBinding::bind(launcher, operands, &problem, &prepared).map(drop)
    }

    /// The launch prepared for the problem `key` describes, or `None` where the routine declines
    /// it.
    pub fn prepare_keyed(&self, key: &CubeStagedConvTuneKey) -> Option<CubeStagedConvPrepared> {
        let problem = self.keyed_problem(key);
        let prepared =
            PreparedLaunch::prepare_composable(&self.hw, &problem, &self.scope_settings).ok()?;
        Some(CubeStagedConvPrepared::new(&problem, &prepared))
    }

    /// The estimate of the launch prepared for the problem `key` describes, or `None` where the
    /// routine declines it.
    pub fn estimate_keyed(&self, key: &CubeStagedConvTuneKey) -> Option<KernelEstimate> {
        let problem = self.keyed_problem(key);
        let prepared = PreparedLaunch::prepare_composable_estimated(
            &self.hw,
            &problem,
            &self.scope_settings,
            WorkspacePolicy::Absent,
            None,
        )
        .ok()?;
        let mut estimate = prepared.estimate()?.clone();
        estimate.demand = Some(problem.demand());
        Some(estimate)
    }
}

impl CubeStagedConvPreparer {
    /// The problem `key` describes, flattened as these settings run it.
    fn keyed_problem(&self, key: &CubeStagedConvTuneKey) -> ConvProblem {
        ConvProblem::from(key).with_flatten(self.settings.flatten)
    }
}
