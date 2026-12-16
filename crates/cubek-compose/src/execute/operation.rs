//! High-level [`ComposedOp`] entry point: validate, rewrite, plan, enumerate candidates, and
//! launch any [`ProblemComposition`].

use core::marker::PhantomData;

use cubecl::client::Client;
use cubecl::tile::launch::Decline;
use cubek_std::Hardware;

use crate::execute::{ComposedCandidate, GraphInputs};
use crate::expand::{MicrokernelSet, StandardMicrokernelSet};
use crate::plan::{
    CompositionKey, MicrokernelCatalog, PreparedPlan, Strategy, plan_candidates, prepare_configured,
};
use crate::problem::{DomainError, ProblemComposition};
use crate::rewrite::rewrite;

/// Non-generic-by-default facade executing any [`ProblemComposition`] through the compositional
/// planner and four scope Routines.
///
/// Downstream crates with domain-specific extensions instantiate `ComposedOp<MyExt, MyMicrokernelSet>`.
#[derive(Debug, Clone)]
pub struct ComposedOp<E = (), M = StandardMicrokernelSet> {
    normalized: ProblemComposition<E>,
    key: CompositionKey<E>,
    _microkernels: PhantomData<M>,
}

impl<E: Clone + PartialEq + Eq + core::hash::Hash + core::fmt::Debug, M> ComposedOp<E, M> {
    /// Validate `problem` and normalize it with all exact algebraic rewrites.
    ///
    /// # Errors
    ///
    /// Returns [`DomainError`] when `problem` violates DAG or subspace invariants.
    pub fn new(problem: ProblemComposition<E>) -> Result<Self, DomainError> {
        problem.validate()?;
        let rewritten = rewrite(&problem);
        rewritten.composition.validate()?;
        let key = CompositionKey::from_composition(&rewritten.composition, Vec::new());
        Ok(Self {
            normalized: rewritten.composition,
            key,
            _microkernels: PhantomData,
        })
    }

    /// Borrow the rewritten, normalized [`ProblemComposition`].
    pub fn problem(&self) -> &ProblemComposition<E> {
        &self.normalized
    }

    /// Borrow the canonical autotune [`CompositionKey`].
    pub fn key(&self) -> &CompositionKey<E> {
        &self.key
    }

    /// Enumerate ranked [`ComposedCandidate`]s on `hw` according to `strategy`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] if no valid plan can run on `hw`.
    pub fn candidates(
        &self,
        hw: &Hardware,
        strategy: &Strategy,
    ) -> Result<Vec<ComposedCandidate<E, M>>, Decline> {
        let plans = self.plans(hw, strategy)?;
        Ok(plans
            .into_iter()
            .map(|plan| ComposedCandidate::new(self.normalized.clone(), plan))
            .collect())
    }

    /// Prepare ranked [`PreparedPlan`]s on `hw` according to `strategy`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] if no valid plan can run on `hw`.
    pub fn plans(
        &self,
        hw: &Hardware,
        strategy: &Strategy,
    ) -> Result<Vec<PreparedPlan<E>>, Decline> {
        match strategy {
            Strategy::Configured(settings) => {
                Ok(vec![prepare_configured(hw, &self.normalized, settings)?])
            }
            Strategy::Heuristic => {
                let catalog = MicrokernelCatalog::standard();
                let plans = plan_candidates(hw, &self.normalized, &catalog);
                if plans.is_empty() {
                    return Err(Decline::Unserved {
                        why: "no valid plan could be prepared for this composition on this hardware",
                    });
                }
                Ok(plans)
            }
        }
    }
}

impl<
    E: Clone + PartialEq + Eq + core::hash::Hash + core::fmt::Debug + Send + Sync + 'static,
    M: MicrokernelSet<E>,
> ComposedOp<E, M>
{
    /// Plan on `hw` using `strategy` and immediately launch the highest-ranked candidate on
    /// `client` over `inputs`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] if planning or binding declines the composition.
    pub fn launch(
        &self,
        client: &Client,
        hw: &Hardware,
        strategy: &Strategy,
        inputs: &GraphInputs,
    ) -> Result<(), Decline> {
        let candidates = self.candidates(hw, strategy)?;
        let best = candidates.first().ok_or(Decline::Unserved {
            why: "planner produced zero candidates",
        })?;
        best.launch(client, inputs)
    }
}
