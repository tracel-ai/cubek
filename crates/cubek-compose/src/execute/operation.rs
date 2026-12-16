//! Top-level [`ComposedOp`] Facade Struct normalizing, planning, and launching any
//! [`ProblemComposition`].

use core::marker::PhantomData;

use cubecl::client::Client;
use cubecl::tile::launch::Decline;
use cubek_std::Hardware;

use crate::execute::{ComposedCandidate, GraphInputs};
use crate::expand::{MicrokernelSet, StandardMicrokernelSet};
use crate::plan::{CompositionKey, Planner, PreparedPlan, ProblemFormats, Strategy};
use crate::problem::{DomainError, ProblemComposition};
use crate::rewrite::Rewriter;
use crate::routines::max_vector_width_for_tensor;

/// Top-level execution facade for a validated, algebraically normalized [`ProblemComposition`].
///
/// # Assumptions
///
/// Runtime tensors passed to [`ComposedOp::launch`] reside on `client`'s device and match the
/// normalized composition's inputs, outputs, and scalar count.
///
/// # Guarantees
///
/// Normalizes the composition once at construction time, respects actual tensor layout alignments
/// when planning launches, and falls back across ranked candidates on `Decline::Unserved`.
#[derive(Debug, Clone)]
pub struct ComposedOp<E = (), M = StandardMicrokernelSet> {
    normalized: ProblemComposition<E>,
    key: CompositionKey<E>,
    _microkernels: PhantomData<M>,
}

impl<
    E: Clone + PartialEq + Eq + core::hash::Hash + core::fmt::Debug + Send + Sync + 'static,
    M: MicrokernelSet<E>,
> ComposedOp<E, M>
{
    /// Validate `problem` and normalize it with exact algebraic rewrites to a fixed point.
    ///
    /// # Errors
    ///
    /// Returns [`DomainError`] if `problem` fails domain validation.
    pub fn new(problem: ProblemComposition<E>) -> Result<Self, DomainError> {
        problem.validate()?;
        let normalized = Rewriter::rewrite(&problem);
        let key = CompositionKey::from_composition(&normalized, Vec::new());
        Ok(Self {
            normalized,
            key,
            _microkernels: PhantomData,
        })
    }

    /// Borrow the algebraically normalized [`ProblemComposition`].
    pub fn problem(&self) -> &ProblemComposition<E> {
        &self.normalized
    }

    /// Borrow the format-independent structural autotune [`CompositionKey`].
    pub fn key(&self) -> &CompositionKey<E> {
        &self.key
    }

    /// Derive a format-bound [`CompositionKey`] for `formats`.
    pub fn key_for(&self, formats: &ProblemFormats) -> CompositionKey<E> {
        CompositionKey::from_composition_with_formats(&self.normalized, formats.clone(), Vec::new())
    }

    /// Enumerate ranked, launchable [`ComposedCandidate`]s for `formats` and `strategy` on `hw`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] if no plan is admitted on `hw`.
    pub fn candidates(
        &self,
        hw: &Hardware,
        formats: &ProblemFormats,
        strategy: &Strategy,
    ) -> Result<Vec<ComposedCandidate<E, M>>, Decline> {
        PlanExecutor::candidates(&self.normalized, hw, formats, strategy, None)
    }

    /// Enumerate ranked [`PreparedPlan`]s for `formats` and `strategy` on `hw`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] if no plan is admitted on `hw`.
    pub fn plans(
        &self,
        hw: &Hardware,
        formats: &ProblemFormats,
        strategy: &Strategy,
    ) -> Result<Vec<PreparedPlan<E>>, Decline> {
        PlanExecutor::plans(&self.normalized, hw, formats, strategy, None)
    }

    /// Plan (respecting actual tensor strides/alignments) and execute on `client` over `inputs`.
    ///
    /// Falls back through remaining candidates when a candidate declines with `Decline::Unserved`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] if every candidate declines, or [`Decline::Broken`] if an
    /// admitted binding fails at launch.
    pub fn launch(
        &self,
        client: &Client,
        hw: &Hardware,
        strategy: &Strategy,
        inputs: &GraphInputs,
    ) -> Result<(), Decline> {
        PlanExecutor::execute::<E, M>(&self.normalized, client, hw, strategy, inputs)
    }
}

struct PlanExecutor;

impl PlanExecutor {
    fn plans<E: Clone + PartialEq>(
        normalized: &ProblemComposition<E>,
        hw: &Hardware,
        formats: &ProblemFormats,
        strategy: &Strategy,
        alignments: Option<&[usize]>,
    ) -> Result<Vec<PreparedPlan<E>>, Decline> {
        match strategy {
            Strategy::Heuristic => Planner::plan_candidates(hw, normalized, formats, alignments),
            Strategy::Configured(settings) => {
                Planner::prepare_configured(hw, normalized, formats, settings, alignments)
                    .map(|p| vec![p])
            }
        }
    }

    fn candidates<
        E: Clone + PartialEq + Eq + core::hash::Hash + core::fmt::Debug + Send + Sync + 'static,
        M: MicrokernelSet<E>,
    >(
        normalized: &ProblemComposition<E>,
        hw: &Hardware,
        formats: &ProblemFormats,
        strategy: &Strategy,
        alignments: Option<&[usize]>,
    ) -> Result<Vec<ComposedCandidate<E, M>>, Decline> {
        let plans = Self::plans(normalized, hw, formats, strategy, alignments)?;
        Ok(plans
            .into_iter()
            .map(|plan| ComposedCandidate::new(normalized.clone(), formats.clone(), plan))
            .collect())
    }

    fn execute<
        E: Clone + PartialEq + Eq + core::hash::Hash + core::fmt::Debug + Send + Sync + 'static,
        M: MicrokernelSet<E>,
    >(
        normalized: &ProblemComposition<E>,
        client: &Client,
        hw: &Hardware,
        strategy: &Strategy,
        inputs: &GraphInputs,
    ) -> Result<(), Decline> {
        let formats = ProblemFormats::from_graph_inputs(inputs);
        let alignments = value_alignments_for_inputs(normalized, hw, inputs);
        let candidates =
            Self::candidates::<E, M>(normalized, hw, &formats, strategy, Some(&alignments))?;
        let mut last_unserved = Decline::Unserved {
            why: "no candidate launched",
        };
        for candidate in &candidates {
            match candidate.launch(client, inputs) {
                Ok(()) => return Ok(()),
                Err(broken @ Decline::Broken { .. }) => return Err(broken),
                Err(other) => last_unserved = other,
            }
        }
        Err(last_unserved)
    }
}

fn value_alignments_for_inputs<E>(
    problem: &ProblemComposition<E>,
    hw: &Hardware,
    inputs: &GraphInputs,
) -> Vec<usize> {
    let mut table = vec![usize::MAX; problem.values.len()];
    for (&vid, tensor) in problem.inputs().iter().zip(&inputs.inputs) {
        table[usize::from(vid.0)] = max_vector_width_for_tensor(hw, tensor);
    }
    for (&vid, tensor) in problem.outputs().iter().zip(&inputs.outputs) {
        table[usize::from(vid.0)] = max_vector_width_for_tensor(hw, tensor);
    }
    table
}
