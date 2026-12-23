//! Public candidate facade ([`Candidate`]) for enumerating, preparing, estimating, and ranking
//! scope-indexed stage implementations.

use std::sync::{Arc, OnceLock};

use cubecl::tile::launch::Decline;
use cubek_std::Hardware;
use cubek_std::microkernel::{KernelEstimate, PredictedTime};
use cubek_std::sink::SinkContract;

use crate::launch::prepared::PreparedLaunch;
use crate::launch::prepared_sink::PreparedSink;
use crate::launch::sink_binding::SinkBinding;
use crate::planning::StagePlan;
use crate::prepare::cube::CubeLaunchPreparer;
use crate::prepare::hypercube::HypercubeLaunchPreparer;
use crate::prepare::plane::PlaneLaunchPreparer;
use crate::prepare::preparer::{LaunchPreparer, PreparedStage};
use crate::prepare::unit::UnitLaunchPreparer;
use crate::select::CostModelCoefficients;
use crate::select::predictor::TimePredictor;
use crate::settings::ScopeSettings;

/// Hardware-admitted candidate configuration for one [`StagePlan`].
///
/// # Assumptions
///
/// - The [`StagePlan`] passed to [`prepare`](Self::prepare), [`prepare_sink`](Self::prepare_sink),
///   [`estimate`](Self::estimate), and [`predicted_time`](Self::predicted_time) is the same stage
///   passed to [`list`](Self::list).
///
/// # Guarantees
///
/// - [`list`](Self::list) returns candidates ordered by ascending predicted execution time, with
///   candidates lacking a predicted time placed last.
/// - Repeated calls to [`prepare`](Self::prepare), [`estimate`](Self::estimate), and
///   [`predicted_time`](Self::predicted_time) reuse the cached pure preparation result.
#[derive(Debug, Clone)]
pub struct Candidate {
    hw: Arc<Hardware>,
    settings: ScopeSettings,
    coefficients: CostModelCoefficients,
    cached: Arc<OnceLock<Result<PreparedStage, Decline>>>,
}

impl Candidate {
    /// Lists all candidates admitted by `hw` for `stage`, sorted by ascending [`PredictedTime`].
    pub fn list(
        hw: &Hardware,
        stage: &StagePlan,
        coefficients: CostModelCoefficients,
    ) -> Vec<Candidate> {
        let shared_hw = Arc::new(hw.clone());
        let all_settings = UnitLaunchPreparer::new()
            .prepare_settings(hw, stage)
            .into_iter()
            .chain(PlaneLaunchPreparer::new().prepare_settings(hw, stage))
            .chain(CubeLaunchPreparer::new().prepare_settings(hw, stage))
            .chain(HypercubeLaunchPreparer::new().prepare_settings(hw, stage));
        let mut entries: Vec<(Option<f64>, Candidate)> = all_settings
            .map(|settings| {
                let candidate = Candidate {
                    hw: Arc::clone(&shared_hw),
                    settings,
                    coefficients,
                    cached: Arc::new(OnceLock::new()),
                };
                let key = candidate.predicted_time(stage).map(|time| time.total_ns);
                (key, candidate)
            })
            .collect();
        entries.sort_by(|(left, _), (right, _)| compare_predicted_ns(*left, *right));
        entries
            .into_iter()
            .map(|(_, candidate)| candidate)
            .collect()
    }

    /// Returns the scope settings represented by this candidate.
    pub fn settings(&self) -> ScopeSettings {
        self.settings
    }

    /// Purely prepares `stage` for this candidate, returning a cached [`PreparedLaunch`].
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when this candidate cannot serve `stage` on the target hardware.
    pub fn prepare(&self, stage: &StagePlan) -> Result<PreparedLaunch, Decline> {
        let prepared = self.prepared_stage(stage)?;
        Ok(PreparedLaunch::from_stage(prepared))
    }

    /// Purely prepares `stage` on `hw` under explicit `settings`, returning a [`PreparedLaunch`].
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when `settings` cannot serve `stage` on `hw`.
    pub fn prepare_with_settings(
        hw: &Hardware,
        stage: &StagePlan,
        settings: &ScopeSettings,
    ) -> Result<PreparedLaunch, Decline> {
        let prepared = prepare_for_settings(hw, stage, settings, None, false)?;
        Ok(PreparedLaunch::from_stage(prepared))
    }

    /// Returns the analytical [`KernelEstimate`] for `stage` on `hw` under explicit `settings`, or
    /// `None` if preparation declines.
    pub fn estimate_with_settings(
        hw: &Hardware,
        stage: &StagePlan,
        settings: &ScopeSettings,
    ) -> Option<KernelEstimate> {
        estimate_for_settings(hw, stage, settings)
    }

    /// Validates `contract` against this candidate's preparation of `stage` and builds a
    /// [`PreparedSink`] from `binding`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when `stage` cannot be prepared or `contract` is violated.
    pub fn prepare_sink(
        &self,
        stage: &StagePlan,
        contract: SinkContract,
        binding: SinkBinding,
    ) -> Result<PreparedSink, Decline> {
        prepare_for_settings(&self.hw, stage, &self.settings, Some(&contract), false)?;
        PreparedSink::try_new(&self.hw, binding)
    }

    /// Returns the analytical [`KernelEstimate`] for `stage`, or `None` if preparation declines.
    pub fn estimate(&self, stage: &StagePlan) -> Option<KernelEstimate> {
        match self.cached.get() {
            Some(Ok(prepared)) => prepared.estimate.clone(),
            Some(Err(_)) => None,
            None => estimate_for_settings(&self.hw, stage, &self.settings),
        }
    }

    /// Returns the analytical [`PredictedTime`] for `stage`, or `None` if preparation declines or
    /// the device omits required throughput rates.
    pub fn predicted_time(&self, stage: &StagePlan) -> Option<PredictedTime> {
        let estimate = self.estimate(stage)?;
        TimePredictor::new(self.coefficients).predict(&self.hw, &estimate)
    }
}

impl Candidate {
    fn prepared_stage(&self, stage: &StagePlan) -> Result<PreparedStage, Decline> {
        self.cached
            .get_or_init(|| prepare_for_settings(&self.hw, stage, &self.settings, None, true))
            .clone()
    }
}

fn prepare_for_settings(
    hw: &Hardware,
    stage: &StagePlan,
    settings: &ScopeSettings,
    contract: Option<&SinkContract>,
    include_estimate: bool,
) -> Result<PreparedStage, Decline> {
    match settings {
        ScopeSettings::Unit(_) => UnitLaunchPreparer::new().prepare_with_estimate(
            hw,
            stage,
            settings,
            contract,
            include_estimate,
        ),
        ScopeSettings::Plane(_) => PlaneLaunchPreparer::new().prepare_with_estimate(
            hw,
            stage,
            settings,
            contract,
            include_estimate,
        ),
        ScopeSettings::Cube(_) => CubeLaunchPreparer::new().prepare_with_estimate(
            hw,
            stage,
            settings,
            contract,
            include_estimate,
        ),
        ScopeSettings::Hypercube(_) => HypercubeLaunchPreparer::new().prepare_with_estimate(
            hw,
            stage,
            settings,
            contract,
            include_estimate,
        ),
    }
}

fn estimate_for_settings(
    hw: &Hardware,
    stage: &StagePlan,
    settings: &ScopeSettings,
) -> Option<KernelEstimate> {
    match settings {
        ScopeSettings::Unit(_) => UnitLaunchPreparer::new().estimate(hw, stage, settings),
        ScopeSettings::Plane(_) => PlaneLaunchPreparer::new().estimate(hw, stage, settings),
        ScopeSettings::Cube(_) => CubeLaunchPreparer::new().estimate(hw, stage, settings),
        ScopeSettings::Hypercube(_) => HypercubeLaunchPreparer::new().estimate(hw, stage, settings),
    }
}

fn compare_predicted_ns(left: Option<f64>, right: Option<f64>) -> core::cmp::Ordering {
    match (left, right) {
        (Some(a), Some(b)) => a.total_cmp(&b),
        (Some(_), None) => core::cmp::Ordering::Less,
        (None, Some(_)) => core::cmp::Ordering::Greater,
        (None, None) => core::cmp::Ordering::Equal,
    }
}

#[cfg(test)]
mod tests {
    use super::Candidate;
    use crate::plan::ExecutionPlan;
    use crate::planning::{ProblemCompositionParts, ProblemNode};
    use crate::problem::{ElementaryProblem, ProblemComposition};
    use crate::select::CostModelCoefficients;
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::{Dimension, Monoid, Space};
    use cubek_std::algebra::Algebra;
    use cubek_std::devices;
    use cubek_std::layout::ColumnRoles;
    use cubek_std::operand::{NodeId, OperandBindingSpec, OperandSpec, ProjectionKind, TensorId};

    const F32: ElemType = ElemType::Float(FloatKind::F32);
    const R: Dimension = Dimension(0);
    const K: Dimension = Dimension(1);

    fn coefficients() -> CostModelCoefficients {
        CostModelCoefficients {
            unit_single_stage_overlap_ratio: 0.25,
            unit_multi_stage_overlap_ratio: 0.75,
            unit_decoded_overlap_ratio: 0.25,
            engine_overlap_ratio: 1.0,
        }
    }

    fn reduction_stage(hw: &cubek_std::Hardware) -> crate::planning::StagePlan {
        let operand = |id, dims: &[Dimension]| OperandSpec {
            id: TensorId::new(id),
            dims: dims.to_vec(),
            projection: ProjectionKind::Direct,
            roles: ColumnRoles::Single,
            is_scalar: false,
        };
        let comp = ProblemComposition::from_parts(ProblemCompositionParts {
            space: Space::new(&[(R, 64), (K, 1024)]),
            operands: vec![operand(0, &[R, K]), operand(1, &[R])],
            nodes: vec![ProblemNode {
                id: NodeId::new(0),
                problem: ElementaryProblem::Reduce {
                    algebra: Algebra::Monoid(Monoid::Sum),
                    dims: vec![K],
                    runtime_k_input: None,
                },
                inputs: vec![TensorId::new(0)],
                outputs: vec![TensorId::new(1)],
                subspace_dims: vec![R, K],
            }],
            inputs: vec![TensorId::new(0)],
            outputs: vec![TensorId::new(1)],
            dynamic_dims: vec![R, K],
        });
        let bindings = [
            OperandBindingSpec::plain(TensorId::new(0), F32),
            OperandBindingSpec::plain(TensorId::new(1), F32),
        ];
        ExecutionPlan::plan(hw, comp, &bindings)
            .expect("valid stage")
            .stages()[0]
            .clone()
    }

    #[test]
    fn list_keeps_only_unit_without_subgroups_and_prepares_on_h100() {
        let no_sub = devices::wgpu_no_subgroups();
        let stage_no_sub = reduction_stage(&no_sub);
        let no_sub_candidates = Candidate::list(&no_sub, &stage_no_sub, coefficients());
        assert!(!no_sub_candidates.is_empty());
        assert!(no_sub_candidates.iter().all(|candidate| matches!(
            candidate.settings(),
            crate::settings::ScopeSettings::Unit(_)
        )));

        let hw = devices::h100();
        let stage = reduction_stage(&hw);
        let candidates = Candidate::list(&hw, &stage, coefficients());
        assert!(!candidates.is_empty());
        assert!(
            candidates
                .iter()
                .any(|c| matches!(c.settings(), crate::settings::ScopeSettings::Cube(_)))
        );
        assert!(
            candidates
                .iter()
                .any(|c| matches!(c.settings(), crate::settings::ScopeSettings::Hypercube(_)))
        );
        let cube = candidates
            .iter()
            .find(|c| matches!(c.settings(), crate::settings::ScopeSettings::Cube(_)))
            .expect("h100 lists cube candidates");
        let prepared = cube.prepare(&stage).expect("cube candidate prepares");
        assert_eq!(prepared.workspace_bytes(), 0);
        assert!(cube.estimate(&stage).is_some());
    }
}
