//! Plane-scope launch preparer ([`PlaneLaunchPreparer`]).

use cubecl::tile::launch::Decline;
use cubek_microkernel::row_store::RowStore;
use cubek_std::Hardware;
use cubek_std::microkernel::KernelEstimate;
use cubek_std::sink::SinkContract;

use crate::planning::StagePlan;
use crate::prepare::preparer::{LaunchPreparer, PreparedStage};
use crate::prepare::reduce::{ReducePreparer, ReduceSpecs};
use crate::prepare::row_reduce::{RowReducePreparer, RowReduceSpecs};
use crate::settings::{PlaneCompositionSettings, ScopeSettings};

const DEFAULT_PLANE_COUNTS: [u32; 3] = [4, 1, 8];

const UNSUPPORTED_SCOPE_SETTINGS: &str = "plane launch preparer accepts only plane scope settings";
const UNSUPPORTED_STAGE: &str =
    "plane launch preparer currently serves reduction and fused row-reduction stages";

/// Prepares and estimates plane-scope reduction and fused row-reduction stages.
#[derive(Debug, Default, Clone, Copy)]
pub struct PlaneLaunchPreparer {}

impl PlaneLaunchPreparer {
    /// Creates a plane-scope launch preparer.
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
        let ScopeSettings::Plane(plane) = *settings else {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_SCOPE_SETTINGS,
            });
        };
        let effective_contract = contract.or(stage.sink_contract.as_ref());
        let problem = &stage.problem;
        if problem.has_selection() || (problem.has_reduction() && ReduceSpecs::is_standalone(stage))
        {
            return ReducePreparer::prepare_plane(
                hw,
                stage,
                &plane,
                effective_contract,
                include_estimate,
            );
        }
        if problem.has_reduction() {
            return RowReducePreparer::prepare_plane(
                hw,
                stage,
                &plane,
                effective_contract,
                include_estimate,
            );
        }
        Err(Decline::Unserved {
            why: UNSUPPORTED_STAGE,
        })
    }
}

impl LaunchPreparer for PlaneLaunchPreparer {
    fn prepare_settings(&self, hw: &Hardware, stage: &StagePlan) -> Vec<ScopeSettings> {
        let problem = &stage.problem;
        if problem.has_selection() || (problem.has_reduction() && ReduceSpecs::is_standalone(stage))
        {
            if hw.plane_size().is_err() || ReduceSpecs::extract(stage).is_err() {
                return Vec::new();
            }
            plane_settings_for(hw, &DEFAULT_PLANE_COUNTS)
        } else if problem.has_reduction() {
            if hw.plane_dim().is_err()
                || !RowReduceSpecs::extract(stage).is_ok_and(|s| s.store == RowStore::Plain)
            {
                return Vec::new();
            }
            plane_settings_for(hw, &[4, 1, 2, 8])
        } else {
            Vec::new()
        }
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

fn plane_settings_for(hw: &Hardware, counts: &[u32]) -> Vec<ScopeSettings> {
    let max_planes = hw.full_cube_planes().max(1) as u32;
    counts
        .iter()
        .copied()
        .filter(|&count| count <= max_planes)
        .map(|planes_per_cube_count| {
            ScopeSettings::Plane(PlaneCompositionSettings {
                planes_per_cube_count,
                ..PlaneCompositionSettings::DEFAULT
            })
        })
        .collect()
}
