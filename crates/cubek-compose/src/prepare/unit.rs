//! Unit-scope launch preparer ([`UnitLaunchPreparer`]).

use cubecl::tile::launch::Decline;
use cubek_std::Hardware;
use cubek_std::microkernel::KernelEstimate;
use cubek_std::sink::SinkContract;

use crate::planning::StagePlan;
use crate::prepare::preparer::{LaunchPreparer, PreparedStage};
use crate::prepare::reduce::{ReducePreparer, ReduceSpecs};
use crate::settings::{ScopeSettings, UnitCompositionSettings};

const DEFAULT_UNIT_COUNTS: [u32; 3] = [128, 64, 256];

const UNSUPPORTED_SCOPE_SETTINGS: &str = "unit launch preparer accepts only unit scope settings";
const UNSUPPORTED_STAGE: &str =
    "unit launch preparer currently serves reduction and zero-fill stages";

/// Prepares and estimates unit-scope reduction and zero-fill stages.
///
/// Runs without requiring subgroup/plane-width guarantees or shared memory.
#[derive(Debug, Default, Clone, Copy)]
pub struct UnitLaunchPreparer {}

impl UnitLaunchPreparer {
    /// Creates a unit-scope launch preparer.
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
        let ScopeSettings::Unit(unit) = *settings else {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_SCOPE_SETTINGS,
            });
        };
        let effective_contract = contract.or(stage.sink_contract.as_ref());
        let problem = &stage.problem;
        if problem.has_reduction() || problem.has_selection() {
            return ReducePreparer::prepare_unit(
                hw,
                stage,
                &unit,
                effective_contract,
                include_estimate,
            );
        }
        if problem.is_pointwise() && ReduceSpecs::is_zero(stage) {
            return ReducePreparer::prepare_unit_zero(
                hw,
                stage,
                &unit,
                effective_contract,
                include_estimate,
            );
        }
        Err(Decline::Unserved {
            why: UNSUPPORTED_STAGE,
        })
    }
}

impl LaunchPreparer for UnitLaunchPreparer {
    fn prepare_settings(&self, hw: &Hardware, stage: &StagePlan) -> Vec<ScopeSettings> {
        if !unit_stage_supported(stage) {
            return Vec::new();
        }
        let max_units = hw.properties.hardware.max_units_per_cube.max(1);
        let mut listed: Vec<ScopeSettings> = DEFAULT_UNIT_COUNTS
            .into_iter()
            .filter(|&count| count <= max_units)
            .map(|units_per_cube_count| {
                ScopeSettings::Unit(UnitCompositionSettings {
                    units_per_cube_count,
                    ..UnitCompositionSettings::DEFAULT
                })
            })
            .collect();
        if listed.is_empty() {
            listed.push(ScopeSettings::Unit(UnitCompositionSettings {
                units_per_cube_count: max_units,
                ..UnitCompositionSettings::DEFAULT
            }));
        }
        listed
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

fn unit_stage_supported(stage: &StagePlan) -> bool {
    let problem = &stage.problem;
    if problem.has_reduction() || problem.has_selection() {
        return ReduceSpecs::extract(stage).is_ok();
    }
    if problem.is_pointwise() {
        return ReduceSpecs::is_zero(stage);
    }
    false
}
