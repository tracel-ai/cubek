//! Cube-scope launch preparer ([`CubeLaunchPreparer`]).

use cubecl::tile::launch::Decline;
use cubek_std::Hardware;
use cubek_std::microkernel::KernelEstimate;
use cubek_std::sink::SinkContract;

use crate::planning::StagePlan;
use crate::prepare::map::{MapPreparer, MapSpecs};
use crate::prepare::preparer::{LaunchPreparer, PreparedStage};
use crate::prepare::reduce::{ReducePreparer, ReduceSpecs};
use crate::prepare::row_reduce::{RowReducePreparer, RowReduceSpecs};
use crate::prepare::window_reduce::{WindowReducePreparer, WindowReduceSpecs};
use crate::settings::{CubeCompositionSettings, ScopeSettings};

const UNSUPPORTED_SCOPE_SETTINGS: &str = "cube launch preparer accepts only cube scope settings";
const UNSUPPORTED_STAGE: &str = "cube launch preparer currently serves reduction, windowed reduction, fused row-reduction, and pointwise map stages";
const ZERO_PLANES: &str = "cube composition requires at least one compute plane";

/// Prepares and estimates cube-scope reduction, windowed reduction, fused row-reduction, and
/// pointwise map stages.
#[derive(Debug, Default, Clone, Copy)]
pub struct CubeLaunchPreparer {}

impl CubeLaunchPreparer {
    /// Creates a cube-scope launch preparer.
    pub const fn new() -> Self {
        Self {}
    }

    pub(crate) fn prepare_with_estimate(
        &self,
        hw: &Hardware,
        stage: &StagePlan,
        settings: &ScopeSettings,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        let ScopeSettings::Cube(cube) = *settings else {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_SCOPE_SETTINGS,
            });
        };
        let effective_contract = contract.or(stage.sink_contract.as_ref());
        let problem = &stage.problem;
        if problem.has_reduction()
            && let Ok(specs) = WindowReduceSpecs::extract(stage)
        {
            return WindowReducePreparer::prepare_cube(
                hw,
                stage,
                &specs,
                &cube,
                effective_contract,
                include_estimate,
            );
        }
        if problem.has_selection() || (problem.has_reduction() && ReduceSpecs::is_standalone(stage))
        {
            return ReducePreparer::prepare_cube(
                hw,
                stage,
                &cube,
                effective_contract,
                include_estimate,
            );
        }
        if problem.has_reduction() {
            check_planes(&cube)?;
            return RowReducePreparer::prepare_cube(
                hw,
                stage,
                &cube,
                effective_contract,
                include_estimate,
            );
        }
        if problem.is_pointwise() {
            check_planes(&cube)?;
            return MapPreparer::prepare_cube(
                hw,
                stage,
                &cube,
                effective_contract,
                include_estimate,
            );
        }
        Err(Decline::Unserved {
            why: UNSUPPORTED_STAGE,
        })
    }
}

impl LaunchPreparer for CubeLaunchPreparer {
    fn prepare_settings(&self, hw: &Hardware, stage: &StagePlan) -> Vec<ScopeSettings> {
        let problem = &stage.problem;
        if problem.has_reduction() && WindowReduceSpecs::extract(stage).is_ok() {
            return WindowReduceSpecs::default_settings();
        }
        if problem.has_selection() || (problem.has_reduction() && ReduceSpecs::is_standalone(stage))
        {
            return match hw.plane_size().is_ok() && ReduceSpecs::extract(stage).is_ok() {
                true => cube_settings_for(&[4, 1, 2, 8]),
                false => Vec::new(),
            };
        }
        if problem.has_reduction() {
            return match RowReduceSpecs::extract(stage).is_ok() {
                true => cube_settings_for(&[4, 1, 2, 8]),
                false => Vec::new(),
            };
        }
        if problem.is_pointwise() {
            return match MapSpecs::extract(stage).is_ok() {
                true => cube_settings_for(&[1, 4]),
                false => Vec::new(),
            };
        }
        Vec::new()
    }

    fn prepare(
        &self,
        hw: &Hardware,
        stage: &StagePlan,
        settings: &ScopeSettings,
        contract: Option<&SinkContract>,
    ) -> Result<PreparedStage, Decline> {
        self.prepare_with_estimate(hw, stage, settings, contract, true)
    }

    fn estimate(
        &self,
        hw: &Hardware,
        stage: &StagePlan,
        settings: &ScopeSettings,
    ) -> Option<KernelEstimate> {
        self.prepare(hw, stage, settings, None).ok()?.estimate
    }
}

fn check_planes(settings: &CubeCompositionSettings) -> Result<(), Decline> {
    if settings.planes_per_cube_count == 0 {
        return Err(Decline::Unserved { why: ZERO_PLANES });
    }
    Ok(())
}

fn cube_settings_for(counts: &[u32]) -> Vec<ScopeSettings> {
    counts
        .iter()
        .copied()
        .map(|planes_per_cube_count| {
            ScopeSettings::Cube(CubeCompositionSettings {
                planes_per_cube_count,
                ..CubeCompositionSettings::DEFAULT
            })
        })
        .collect()
}
