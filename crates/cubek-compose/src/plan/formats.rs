//! Binding-time storage formats and accumulation precision ([`ProblemFormats`]).

use cubecl::ir::{ElemType, FloatKind};

use crate::execute::GraphInputs;
use crate::problem::{ProblemComposition, ValueId};

/// Default accumulation element type (`f32`) for fused intermediates and reductions.
pub const DEFAULT_ACCUM_ELEM: ElemType = ElemType::Float(FloatKind::F32);

/// Storage element types of external inputs and outputs plus accumulation precision, separated
/// from the pure-math [`ProblemComposition`].
///
/// # Assumptions
///
/// `inputs.len()` matches `problem.inputs().len()` and `outputs.len()` matches
/// `problem.outputs().len()`.
///
/// # Guarantees
///
/// Maps every `ValueId` in a `ProblemComposition` to its concrete `ElemType` without embedding
/// precision choices inside the mathematical DAG.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ProblemFormats {
    /// Storage element type per external input in `ProblemComposition::inputs()` order.
    pub inputs: Vec<ElemType>,
    /// Storage element type per external output in `ProblemComposition::outputs()` order.
    pub outputs: Vec<ElemType>,
    /// Accumulation element type used for intermediates, reductions, and contractions.
    pub accum: ElemType,
}

impl ProblemFormats {
    /// Construct [`ProblemFormats`] with default `f32` accumulation precision.
    pub fn new(inputs: Vec<ElemType>, outputs: Vec<ElemType>) -> Self {
        Self {
            inputs,
            outputs,
            accum: DEFAULT_ACCUM_ELEM,
        }
    }

    /// Construct uniform [`ProblemFormats`] where every external input and output shares `elem`.
    pub fn uniform(input_count: usize, output_count: usize, elem: ElemType) -> Self {
        Self {
            inputs: vec![elem; input_count],
            outputs: vec![elem; output_count],
            accum: DEFAULT_ACCUM_ELEM,
        }
    }

    /// Override the accumulation element type.
    pub const fn with_accum(mut self, accum: ElemType) -> Self {
        self.accum = accum;
        self
    }

    /// Derive [`ProblemFormats`] directly from runtime [`GraphInputs`].
    pub fn from_graph_inputs(inputs: &GraphInputs) -> Self {
        Self {
            inputs: inputs.inputs.iter().map(|t| t.elem()).collect(),
            outputs: inputs.outputs.iter().map(|t| t.elem()).collect(),
            accum: DEFAULT_ACCUM_ELEM,
        }
    }

    /// Resolve the concrete `ElemType` of `vid` in `problem`.
    pub fn elem_for_value<E>(&self, problem: &ProblemComposition<E>, vid: ValueId) -> ElemType {
        if let Some(pos) = problem.inputs.iter().position(|&id| id == vid) {
            return self.inputs.get(pos).copied().unwrap_or(self.accum);
        }
        if let Some(pos) = problem.outputs.iter().position(|&id| id == vid) {
            return self.outputs.get(pos).copied().unwrap_or(self.accum);
        }
        self.accum
    }

    /// Project parent [`ProblemFormats`] onto a sub-stage composition produced by a fusion cut.
    pub fn project_for_stage<E>(
        &self,
        parent: &ProblemComposition<E>,
        stage: &ProblemComposition<E>,
        value_map: &[ValueId],
    ) -> Self {
        let inputs = stage
            .inputs()
            .iter()
            .map(|&lid| self.elem_for_value(parent, value_map[usize::from(lid.0)]))
            .collect();
        let outputs = stage
            .outputs()
            .iter()
            .map(|&lid| self.elem_for_value(parent, value_map[usize::from(lid.0)]))
            .collect();
        Self {
            inputs,
            outputs,
            accum: self.accum,
        }
    }
}
