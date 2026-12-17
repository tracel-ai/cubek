//! Public candidate facade ([`Candidate`]) for enumerating, preparing, estimating, and ranking
//! scope-indexed stage implementations.

use std::sync::{Arc, OnceLock};

use cubecl::tile::launch::Decline;
use cubek_std::Hardware;
use cubek_std::microkernel::{KernelEstimate, PredictedTime};
use cubek_std::sink::SinkContract;

use crate::compile::StagePlan;
use crate::launch::cube_sink_launcher::CubeSinkBinding;
use crate::launch::prepared::PreparedLaunch;
use crate::launch::prepared_sink::PreparedSink;
use crate::prepare::cube::CubeLaunchPreparer;
use crate::prepare::preparer::{LaunchPreparer, PreparedStage};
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
        let mut entries: Vec<(Option<f64>, Candidate)> = CubeLaunchPreparer::new()
            .prepare_settings(hw, stage)
            .into_iter()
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
        binding: CubeSinkBinding,
    ) -> Result<PreparedSink, Decline> {
        CubeLaunchPreparer::new().prepare(&self.hw, stage, &self.settings, Some(&contract))?;
        PreparedSink::new_cube(&self.hw, binding)
    }

    /// Returns the analytical [`KernelEstimate`] for `stage`, or `None` if preparation declines.
    pub fn estimate(&self, stage: &StagePlan) -> Option<KernelEstimate> {
        match self.cached.get() {
            Some(Ok(prepared)) => prepared.estimate.clone(),
            Some(Err(_)) => None,
            None => CubeLaunchPreparer::new().estimate(&self.hw, stage, &self.settings),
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
            .get_or_init(|| {
                CubeLaunchPreparer::new().prepare(&self.hw, stage, &self.settings, None)
            })
            .clone()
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
    use crate::problem::{ElementaryProblem, ProblemComposition, ProblemNode};
    use crate::select::CostModelCoefficients;
    use cubecl::features::MmaConfig;
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::quant::scheme::{QuantScheme, QuantStore, QuantValue};
    use cubecl::tile::Space;
    use cubek_std::algebra::Semiring;
    use cubek_std::devices;
    use cubek_std::layout::ColumnRoles;
    use cubek_std::matmul_dimensions::{K, M, N};
    use cubek_std::operand::{NodeId, OperandSpec, ProjectionKind, TensorId};

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);

    fn coefficients() -> CostModelCoefficients {
        CostModelCoefficients {
            unit_single_stage_overlap_ratio: 0.25,
            unit_multi_stage_overlap_ratio: 0.75,
            unit_decoded_overlap_ratio: 0.25,
            engine_overlap_ratio: 1.0,
        }
    }

    fn contraction_stage(hw: &cubek_std::Hardware) -> crate::compile::StagePlan {
        let operand = |id, dims: &[cubecl::tile::Dimension]| OperandSpec {
            id: TensorId::new(id),
            scheme: QuantScheme::new(QuantValue::F16, QuantStore::Native),
            storage_elem: F16,
            dims: dims.to_vec(),
            codebook: None,
            projection: ProjectionKind::Direct,
            roles: ColumnRoles::Single,
            is_scalar: false,
        };
        let comp = ProblemComposition {
            space: Space::new(&[(M, 128), (N, 128), (K, 64)]),
            operands: vec![
                operand(0, &[M, K]),
                operand(1, &[K, N]),
                operand(2, &[M, N]),
            ],
            nodes: vec![ProblemNode {
                id: NodeId::new(0),
                problem: ElementaryProblem::Contract {
                    semiring: Semiring::AddMul,
                    dims: vec![K],
                    accum_elem: F32,
                },
                inputs: vec![TensorId::new(0), TensorId::new(1)],
                outputs: vec![TensorId::new(2)],
                subspace_dims: vec![M, N, K],
            }],
            inputs: vec![TensorId::new(0), TensorId::new(1)],
            outputs: vec![TensorId::new(2)],
            dynamic_dims: vec![],
        };
        ExecutionPlan::compile(hw, comp, &[])
            .expect("valid stage")
            .stages()[0]
            .clone()
    }

    #[test]
    fn list_is_empty_without_subgroups_and_prepares_on_h100() {
        let no_sub = devices::wgpu_no_subgroups();
        let stage_no_sub = contraction_stage(&no_sub);
        assert!(Candidate::list(&no_sub, &stage_no_sub, coefficients()).is_empty());

        let hw = devices::offering_cmma(
            devices::h100(),
            [MmaConfig {
                a_type: F16,
                b_type: F16,
                cd_type: F32,
                m: 16,
                n: 16,
                k: 16,
            }],
        );
        let stage = contraction_stage(&hw);
        let candidates = Candidate::list(&hw, &stage, coefficients());
        assert!(!candidates.is_empty());
        let first = &candidates[0];
        let prepared = first.prepare(&stage).expect("first candidate prepares");
        assert_eq!(prepared.workspace_bytes(), 0);
        assert!(first.estimate(&stage).is_some());
    }
}
