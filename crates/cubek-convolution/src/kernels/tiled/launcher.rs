use crate::kernels::tiled::{
    ConvBinding, ConvProblem, ConvRoutineKind, ConvTensors, CubeStagedConvSettings,
    routines::CubeStagedConvSettingsLister,
};
use cubecl::tile::launch::Decline;
use cubek_compose::PreparedLaunch;
use cubek_std::Hardware;
use cubek_std::routine::{ROUTINE_LISTS_NO_SETTING, first_served};

/// Launches a convolution by the routine a [`ConvRoutineKind`] names.
#[derive(Debug, Clone, Copy)]
pub struct ConvLauncher {
    strategy: ConvRoutineKind,
}

impl ConvLauncher {
    pub fn new(strategy: ConvRoutineKind) -> Self {
        Self { strategy }
    }

    /// `tensors` launched on `hw` by the strategy's routine, at the setting it names or finds.
    /// Nothing is launched where the output is empty.
    ///
    /// # Assumptions
    ///
    /// `hw` describes the device of the tensors' client.
    ///
    /// # Errors
    ///
    /// Why the routine declines the convolution on `hw`.
    pub fn launch(&self, hw: &Hardware, tensors: ConvTensors) -> Result<(), Decline> {
        if tensors.is_empty() {
            return Ok(());
        }
        match self.strategy {
            ConvRoutineKind::CubeStaged(Some(pinned)) => {
                let problem = tensors.problem().with_flatten(pinned.flatten);
                let scope_settings = pinned.to_scope_settings();
                let prepared = PreparedLaunch::prepare_composable(hw, &problem, &scope_settings)?;
                ConvBinding::execute_conv_launch(&prepared, &problem, tensors)
            }
            ConvRoutineKind::CubeStaged(None) => {
                let problem = tensors.problem();
                let prepared = Self::prepare_first_cube_staged(hw, &problem)?;
                ConvBinding::execute_conv_launch(&prepared, &problem, tensors)
            }
            ConvRoutineKind::PlaneWindow => {
                let problem = tensors.problem();
                let prepared = Self::prepare_first_plane_window(hw, &problem)?;
                ConvBinding::execute_conv_launch(&prepared, &problem, tensors)
            }
        }
    }

    /// Lists cube-staged settings for `hw` and returns the first that prepares `problem`.
    pub fn prepare_first_cube_staged(
        hw: &Hardware,
        problem: &ConvProblem,
    ) -> Result<PreparedLaunch, Decline> {
        let settings: Vec<CubeStagedConvSettings> = CubeStagedConvSettingsLister::on(hw)
            .map(|lister| lister.list())
            .unwrap_or_default();
        first_served(
            settings.iter().map(|s| {
                let scope = s.to_scope_settings();
                PreparedLaunch::prepare_composable(hw, problem, &scope)
            }),
            ROUTINE_LISTS_NO_SETTING,
        )
    }

    /// Lists plane-window settings for `hw` and returns the first that prepares `problem`.
    pub fn prepare_first_plane_window(
        hw: &Hardware,
        problem: &ConvProblem,
    ) -> Result<PreparedLaunch, Decline> {
        let settings = ConvRoutineKind::plane_window_scope_settings(hw);
        first_served(
            settings
                .iter()
                .map(|scope| PreparedLaunch::prepare_composable(hw, problem, scope)),
            ROUTINE_LISTS_NO_SETTING,
        )
    }
}
