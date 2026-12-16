//! Incremental [`CompositionBuilder`] for assembling valid [`ProblemComposition`] DAGs.

use cubecl::ir::ElemType;
use cubecl::tile::{Dimension, Semiring, Space};
use cubek_std::expr::{ExprTree, ReductionAlgebra, ScalarId};

use crate::problem::{DomainError, ProblemComposition, ProblemNode, ValueId, ValueSpec};

/// Incremental builder for constructing a validated [`ProblemComposition`] over one shared `Space`.
///
/// # Assumptions
///
/// Every [`ValueId`] passed to a node-adding method was produced by this builder, and total
/// values and runtime scalars each fit in `u16`.
///
/// # Guarantees
///
/// [`CompositionBuilder::build`] validates the completed DAG and returns a topologically ordered
/// [`ProblemComposition`] or a [`DomainError`].
#[derive(Debug, Clone)]
pub struct CompositionBuilder<E = ()> {
    space: Space,
    /// Value specifications accumulated in insertion order (Arrival Usage and Position Usage).
    values: Vec<ValueSpec>,
    /// External input value identifiers in declaration order (Arrival Usage).
    inputs: Vec<ValueId>,
    /// Caller-observed output value identifiers in declaration order (Arrival Usage).
    outputs: Vec<ValueId>,
    /// Nodes accumulated in topological order (Arrival Usage).
    nodes: Vec<ProblemNode<E>>,
    scalar_count: u16,
}

impl<E> CompositionBuilder<E> {
    /// Start building a [`ProblemComposition`] over `space`.
    pub fn new(space: Space) -> Self {
        Self {
            space,
            values: Vec::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            nodes: Vec::new(),
            scalar_count: 0,
        }
    }

    /// Declare an external input tensor spanning `dimensions` with element type `elem`.
    pub fn input(&mut self, dimensions: &[Dimension], elem: ElemType) -> ValueId {
        let id = self.push_value(ValueSpec::new(dimensions, elem));
        self.inputs.push(id);
        id
    }

    /// Allocate a runtime scalar parameter and return its [`ScalarId`].
    pub fn scalar(&mut self) -> ScalarId {
        let id = ScalarId(self.scalar_count);
        self.scalar_count = self
            .scalar_count
            .checked_add(1)
            .expect("composition exceeds u16::MAX scalars");
        id
    }

    /// Mark `id` as a caller-observed output of the composition.
    pub fn output(&mut self, id: ValueId) {
        if !self.outputs.contains(&id) {
            self.outputs.push(id);
        }
    }

    /// Mark every value in `ids` as a caller-observed output of the composition.
    pub fn outputs(&mut self, ids: &[ValueId]) {
        for &id in ids {
            self.output(id);
        }
    }

    /// Add a pointwise `Map` node evaluating `expr` over `inputs`, producing a value on
    /// `out_dimensions` with element type `elem`.
    pub fn map(
        &mut self,
        inputs: &[ValueId],
        expr: ExprTree,
        out_dimensions: &[Dimension],
        elem: ElemType,
    ) -> ValueId {
        let out = self.push_value(ValueSpec::new(out_dimensions, elem));
        self.nodes.push(ProblemNode::Map {
            inputs: inputs.to_vec(),
            expr,
            out,
        });
        out
    }

    /// Add a `Reduce` node folding `input` along `dims` under `algebra`, inferring output
    /// dimensions as `input`'s dimensions minus `dims`.
    pub fn reduce(
        &mut self,
        algebra: impl Into<ReductionAlgebra>,
        dims: &[Dimension],
        input: ValueId,
        elem: ElemType,
    ) -> ValueId {
        let out_dims = self.values[usize::from(input.0)].dimensions_without(dims);
        let out = self.push_value(ValueSpec {
            dimensions: out_dims,
            elem,
        });
        self.nodes.push(ProblemNode::Reduce {
            algebra: algebra.into(),
            dims: dims.to_vec(),
            input,
            auxiliary: None,
            out,
        });
        out
    }

    /// Add a coupled `Reduce` node (such as `OnlineSoftmaxProduct`) with an `auxiliary` operand.
    pub fn coupled_reduce(
        &mut self,
        algebra: impl Into<ReductionAlgebra>,
        dims: &[Dimension],
        input: ValueId,
        auxiliary: ValueId,
        out_dimensions: &[Dimension],
        elem: ElemType,
    ) -> ValueId {
        let out = self.push_value(ValueSpec::new(out_dimensions, elem));
        self.nodes.push(ProblemNode::Reduce {
            algebra: algebra.into(),
            dims: dims.to_vec(),
            input,
            auxiliary: Some(auxiliary),
            out,
        });
        out
    }

    /// Add a bilinear `Contract` node multiplying `lhs` and `rhs` along `dims` under `semiring`.
    pub fn contract(
        &mut self,
        semiring: Semiring,
        dims: &[Dimension],
        lhs: ValueId,
        rhs: ValueId,
        out_dimensions: &[Dimension],
        elem: ElemType,
    ) -> ValueId {
        let out = self.push_value(ValueSpec::new(out_dimensions, elem));
        self.nodes.push(ProblemNode::Contract {
            semiring,
            dims: dims.to_vec(),
            lhs,
            rhs,
            out,
        });
        out
    }

    /// Add a prefix `Scan` node along `dim` under `algebra`, preserving `input`'s dimensions.
    pub fn scan(
        &mut self,
        algebra: impl Into<ReductionAlgebra>,
        dim: Dimension,
        inclusive: bool,
        input: ValueId,
        elem: ElemType,
    ) -> ValueId {
        let out_dims = self.values[usize::from(input.0)].dimensions.clone();
        let out = self.push_value(ValueSpec {
            dimensions: out_dims,
            elem,
        });
        self.nodes.push(ProblemNode::Scan {
            algebra: algebra.into(),
            dim,
            inclusive,
            input,
            out,
        });
        out
    }

    /// Add a `Scatter` node pushing `input` into `out_dimensions` at indices computed by `index`.
    pub fn scatter(
        &mut self,
        algebra: impl Into<ReductionAlgebra>,
        index: ExprTree,
        index_inputs: &[ValueId],
        input: ValueId,
        out_dimensions: &[Dimension],
        elem: ElemType,
    ) -> ValueId {
        let out = self.push_value(ValueSpec::new(out_dimensions, elem));
        self.nodes.push(ProblemNode::Scatter {
            algebra: algebra.into(),
            index,
            index_inputs: index_inputs.to_vec(),
            input,
            out,
        });
        out
    }

    /// Add a domain `Extension` node producing one output per `(dimensions, elem)` entry.
    pub fn extension(
        &mut self,
        inputs: &[ValueId],
        out_specs: &[(&[Dimension], ElemType)],
        payload: E,
    ) -> Vec<ValueId> {
        let outputs: Vec<ValueId> = out_specs
            .iter()
            .map(|&(dims, elem)| self.push_value(ValueSpec::new(dims, elem)))
            .collect();
        self.nodes.push(ProblemNode::Extension {
            inputs: inputs.to_vec(),
            outputs: outputs.clone(),
            payload,
        });
        outputs
    }

    /// Validate and finalize the [`ProblemComposition`].
    ///
    /// # Errors
    ///
    /// Returns [`DomainError`] if the assembled composition violates any structural invariant.
    pub fn build(self) -> Result<ProblemComposition<E>, DomainError> {
        let composition = ProblemComposition {
            space: self.space,
            values: self.values,
            inputs: self.inputs,
            outputs: self.outputs,
            nodes: self.nodes,
            scalar_count: self.scalar_count,
        };
        composition.validate()?;
        Ok(composition)
    }
}

impl<E> CompositionBuilder<E> {
    fn push_value(&mut self, spec: ValueSpec) -> ValueId {
        let id = ValueId(
            u16::try_from(self.values.len()).expect("composition exceeds u16::MAX values"),
        );
        self.values.push(spec);
        id
    }
}
