//! Hypercube-scope launch preparer ([`HypercubeLaunchPreparer`]) backed by
//! [`HypercubeArrivalGate`].

use cubecl::tile::launch::Decline;
use cubek_microkernel::arrival::HypercubeArrivalGate;
use cubek_std::Hardware;
use cubek_std::microkernel::KernelEstimate;
use cubek_std::sink::SinkContract;

use crate::planning::StagePlan;
use crate::prepare::preparer::{LaunchPreparer, PreparedStage};
use crate::prepare::reduce::{ReducePreparer, ReduceSpecs};
use crate::settings::{HypercubeCompositionSettings, ScopeSettings};

const UNSUPPORTED_SCOPE_SETTINGS: &str =
    "hypercube launch preparer accepts only hypercube scope settings";
const UNSUPPORTED_STAGE: &str = "hypercube launch preparer currently serves only reduction stages";

/// Prepares and estimates hypercube-scope split-reduction stages merged across cubes.
#[derive(Debug, Default, Clone, Copy)]
pub struct HypercubeLaunchPreparer {}

impl HypercubeLaunchPreparer {
    /// Creates a hypercube-scope launch preparer.
    pub const fn new() -> Self {
        Self {}
    }
}

impl LaunchPreparer for HypercubeLaunchPreparer {
    fn prepare_settings(&self, hw: &Hardware, stage: &StagePlan) -> Vec<ScopeSettings> {
        let problem = &stage.problem;
        if !problem.has_contraction() && (problem.has_reduction() || problem.has_selection()) {
            if hw.plane_size().is_err()
                || HypercubeArrivalGate::runs_on(hw).is_err()
                || ReduceSpecs::extract(stage).is_err()
            {
                return Vec::new();
            }
            vec![ScopeSettings::Hypercube(
                HypercubeCompositionSettings::DEFAULT,
            )]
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
        let ScopeSettings::Hypercube(hc) = *settings else {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_SCOPE_SETTINGS,
            });
        };
        let effective_contract = contract.or(stage.sink_contract.as_ref());
        let problem = &stage.problem;
        if !problem.has_contraction() && (problem.has_reduction() || problem.has_selection()) {
            ReducePreparer::prepare_hypercube(hw, stage, &hc, effective_contract)
        } else {
            Err(Decline::Unserved {
                why: UNSUPPORTED_STAGE,
            })
        }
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
