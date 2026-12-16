//! Incremental [`CompositionBuilder`] for assembling pure-math [`ProblemComposition`] DAGs.

use cubecl::tile::{Dimension, Semiring, Space};
use cubek_std::expr::{ExprBuilder, ExprId, ExprNode, ExprTree, ReductionAlgebra, ScalarId};

use crate::problem::{DomainError, ProblemComposition, ProblemNode, ValueId, ValueSpec};

/// Incremental builder for constructing a validated, pure-math [`ProblemComposition`] over one
/// shared [`Space`].
///
/// Output subspaces of [`map`](Self::map), [`reduce`](Self::reduce),
/// [`coupled_reduce`](Self::coupled_reduce), [`contract`](Self::contract), and
/// [`scan`](Self::scan) are inferred automatically as canonical unordered subsets of `Space`.
/// Storage formats and precision policy are never specified here; they are bound at planning and
/// launch time via [`ProblemFormats`](crate::ProblemFormats).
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

    /// Declare an external input tensor whose axes map to `dimensions`.
    pub fn input(&mut self, dimensions: &[Dimension]) -> ValueId {
        let id = self.push_value(ValueSpec::new(dimensions));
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

    /// Mark `id` as a caller-observed output whose external buffer lays its dimensions out in
    /// `axes` order (e.g. a transposed output `[N, M]`).
    ///
    /// # Panics
    ///
    /// Panics if `axes` is not a permutation of `id`'s subspace dimensions.
    pub fn output_ordered(&mut self, id: ValueId, axes: &[Dimension]) {
        let existing = &self.values[usize::from(id.0)];
        let candidate = ValueSpec::new(axes);
        assert!(
            existing.same_dimensions(&candidate),
            "output_ordered axes must be a permutation of value's subspace dimensions"
        );
        self.values[usize::from(id.0)] = candidate;
        self.output(id);
    }

    /// Mark every value in `ids` as a caller-observed output of the composition.
    pub fn outputs(&mut self, ids: &[ValueId]) {
        for &id in ids {
            self.output(id);
        }
    }

    /// Add a pointwise `Map` node over fixed-arity `inputs`, building its [`ExprTree`] through a
    /// closure and inferring the output subspace automatically.
    ///
    /// The closure runs on the host to emit a pure, inspectable [`ExprTree`] AST.
    pub fn map<const N: usize>(
        &mut self,
        inputs: &[ValueId; N],
        build_expr: impl FnOnce(&mut ExprBuilder, [ExprId; N]) -> ExprId,
    ) -> ValueId {
        let expr = build_expr_tree(build_expr);
        self.map_tree(inputs, expr)
    }

    /// Add a pointwise `Map` node over fixed-arity `inputs` with an explicit output subspace
    /// `out_dimensions` (useful for constant/broadcast generators whose subspace is larger than
    /// their inputs).
    pub fn map_on<const N: usize>(
        &mut self,
        inputs: &[ValueId; N],
        out_dimensions: &[Dimension],
        build_expr: impl FnOnce(&mut ExprBuilder, [ExprId; N]) -> ExprId,
    ) -> ValueId {
        let expr = build_expr_tree(build_expr);
        self.map_tree_on(inputs, expr, out_dimensions)
    }

    /// Add a pointwise `Map` node evaluating a pre-built `expr` over `inputs`, inferring the
    /// output subspace automatically from `inputs` and `expr`.
    pub fn map_tree(&mut self, inputs: &[ValueId], expr: ExprTree) -> ValueId {
        let out_dims = self.infer_map_dimensions(inputs, &expr);
        self.map_tree_on(inputs, expr, &out_dims)
    }

    /// Add a pointwise `Map` node evaluating a pre-built `expr` over `inputs` on explicit
    /// `out_dimensions`.
    pub fn map_tree_on(
        &mut self,
        inputs: &[ValueId],
        expr: ExprTree,
        out_dimensions: &[Dimension],
    ) -> ValueId {
        let out = self.push_value(ValueSpec::new(out_dimensions));
        self.nodes.push(ProblemNode::Map {
            inputs: inputs.to_vec(),
            expr,
            out,
        });
        out
    }

    /// Add a `Reduce` node folding `input` along `dims` under `algebra`, inferring output
    /// dimensions as `dims(input) \ dims` in canonical `Space` order.
    pub fn reduce(
        &mut self,
        algebra: impl Into<ReductionAlgebra>,
        dims: &[Dimension],
        input: ValueId,
    ) -> ValueId {
        let out_dims = self.canonical_dims_from(
            self.values[usize::from(input.0)]
                .dimensions
                .iter()
                .copied()
                .filter(|d| !dims.contains(d)),
        );
        let out = self.push_value(ValueSpec {
            dimensions: out_dims,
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

    /// Add a coupled `Reduce` node (such as `OnlineSoftmaxProduct`) with an `auxiliary` operand,
    /// inferring output dimensions as `(dims(input) ∪ dims(auxiliary)) \ dims` in `Space` order.
    pub fn coupled_reduce(
        &mut self,
        algebra: impl Into<ReductionAlgebra>,
        dims: &[Dimension],
        input: ValueId,
        auxiliary: ValueId,
    ) -> ValueId {
        let out_dims = self.canonical_dims_from(
            self.values[usize::from(input.0)]
                .dimensions
                .iter()
                .chain(&self.values[usize::from(auxiliary.0)].dimensions)
                .copied()
                .filter(|d| !dims.contains(d)),
        );
        let out = self.push_value(ValueSpec {
            dimensions: out_dims,
        });
        self.nodes.push(ProblemNode::Reduce {
            algebra: algebra.into(),
            dims: dims.to_vec(),
            input,
            auxiliary: Some(auxiliary),
            out,
        });
        out
    }

    /// Add a bilinear `Contract` node multiplying `lhs` and `rhs` along `dims` under `semiring`,
    /// inferring output dimensions as `(dims(lhs) ∪ dims(rhs)) \ dims` in canonical `Space` order.
    pub fn contract(
        &mut self,
        semiring: Semiring,
        dims: &[Dimension],
        lhs: ValueId,
        rhs: ValueId,
    ) -> ValueId {
        let out_dims = self.canonical_dims_from(
            self.values[usize::from(lhs.0)]
                .dimensions
                .iter()
                .chain(&self.values[usize::from(rhs.0)].dimensions)
                .copied()
                .filter(|d| !dims.contains(d)),
        );
        let out = self.push_value(ValueSpec {
            dimensions: out_dims,
        });
        self.nodes.push(ProblemNode::Contract {
            semiring,
            dims: dims.to_vec(),
            lhs,
            rhs,
            out,
        });
        out
    }

    /// Add a prefix `Scan` node along `dim` under `algebra`, preserving `input`'s subspace.
    pub fn scan(
        &mut self,
        algebra: impl Into<ReductionAlgebra>,
        dim: Dimension,
        inclusive: bool,
        input: ValueId,
    ) -> ValueId {
        let out_dims = self.values[usize::from(input.0)].dimensions.clone();
        let out = self.push_value(ValueSpec {
            dimensions: out_dims,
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
    ) -> ValueId {
        let out = self.push_value(ValueSpec::new(out_dimensions));
        self.nodes.push(ProblemNode::Scatter {
            algebra: algebra.into(),
            index,
            index_inputs: index_inputs.to_vec(),
            input,
            out,
        });
        out
    }

    /// Add a domain `Extension` node producing one output per subspace in `out_dimensions`.
    pub fn extension(
        &mut self,
        inputs: &[ValueId],
        out_dimensions: &[&[Dimension]],
        payload: E,
    ) -> Vec<ValueId> {
        let outputs: Vec<ValueId> = out_dimensions
            .iter()
            .map(|dims| self.push_value(ValueSpec::new(dims)))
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

    /// Infer the output subspace of a `Map` node as the union of:
    /// - every input's dimensions except role dimensions strictly consumed by `ExprNode::Restrict`
    ///   (without any unrestricted `ExprNode::Input` reference to that slot), plus
    /// - any `ExprNode::Coord(dim)` referenced in `expr`,
    ///   ordered canonically according to `self.space`.
    fn infer_map_dimensions(&self, inputs: &[ValueId], expr: &ExprTree) -> Vec<Dimension> {
        let mut present: Vec<Dimension> = Vec::new();
        for (slot_idx, &vid) in inputs.iter().enumerate() {
            let slot = cubek_std::expr::ExprInput(slot_idx as u16);
            let has_unrestricted = expr
                .nodes
                .iter()
                .any(|node| matches!(*node, ExprNode::Input(s) if s == slot));
            let restricted_dims: Vec<Dimension> = expr
                .nodes
                .iter()
                .filter_map(|node| match *node {
                    ExprNode::Restrict {
                        input: s,
                        dimension,
                        ..
                    } if s == slot => Some(dimension),
                    _ => None,
                })
                .collect();

            for &dim in &self.values[usize::from(vid.0)].dimensions {
                let consumed_only_by_restrict = !has_unrestricted && restricted_dims.contains(&dim);
                if !consumed_only_by_restrict && !present.contains(&dim) {
                    present.push(dim);
                }
            }
        }
        for node in &expr.nodes {
            if let ExprNode::Coord(dim) = *node
                && !present.contains(&dim)
            {
                present.push(dim);
            }
        }
        self.canonical_dims_from(present)
    }

    /// Order a collection of dimensions canonically according to `self.space`, dropping duplicates.
    fn canonical_dims_from(&self, dims: impl IntoIterator<Item = Dimension>) -> Vec<Dimension> {
        let mut raw = Vec::new();
        for dim in dims {
            if !raw.contains(&dim) {
                raw.push(dim);
            }
        }
        let mut ordered = Vec::with_capacity(raw.len());
        for i in 0..self.space.rank() {
            let d = self.space.dimension_at(i);
            if raw.contains(&d) {
                ordered.push(d);
            }
        }
        for d in raw {
            if !ordered.contains(&d) {
                ordered.push(d);
            }
        }
        ordered
    }
}

fn build_expr_tree<const N: usize>(
    build_expr: impl FnOnce(&mut ExprBuilder, [ExprId; N]) -> ExprId,
) -> ExprTree {
    let mut e = ExprTree::builder();
    let args = core::array::from_fn(|i| e.input(i as u16));
    let root = build_expr(&mut e, args);
    prune_unreachable(e.finish(root))
}

/// Compact `tree` to only nodes reachable from `tree.root`, so unused closure arguments (for
/// example when a closure restricts an input via `e.restrict(...)`) leave no dead `Input` nodes.
fn prune_unreachable(tree: ExprTree) -> ExprTree {
    let len = tree.nodes.len();
    let mut reachable = vec![false; len];
    let mut stack = vec![usize::from(tree.root.0)];
    while let Some(idx) = stack.pop() {
        if reachable[idx] {
            continue;
        }
        reachable[idx] = true;
        match tree.nodes[idx] {
            ExprNode::Unary { operand, .. } | ExprNode::Cast { operand, .. } => {
                stack.push(usize::from(operand.0));
            }
            ExprNode::Binary { lhs, rhs, .. } => {
                stack.push(usize::from(lhs.0));
                stack.push(usize::from(rhs.0));
            }
            ExprNode::Select {
                cond,
                then_val,
                else_val,
            } => {
                stack.push(usize::from(cond.0));
                stack.push(usize::from(then_val.0));
                stack.push(usize::from(else_val.0));
            }
            ExprNode::Input(_)
            | ExprNode::Restrict { .. }
            | ExprNode::Coord(_)
            | ExprNode::Scalar(_)
            | ExprNode::ConstantBits(_) => {}
        }
    }
    if reachable.iter().all(|&r| r) {
        return tree;
    }

    let mut remap = vec![ExprId(0); len];
    let mut compact = Vec::with_capacity(len);
    for (idx, node) in tree.nodes.into_iter().enumerate() {
        if !reachable[idx] {
            continue;
        }
        let new_id = ExprId(compact.len() as u16);
        remap[idx] = new_id;
        let remapped = match node {
            ExprNode::Unary { op, operand } => ExprNode::Unary {
                op,
                operand: remap[usize::from(operand.0)],
            },
            ExprNode::Binary { op, lhs, rhs } => ExprNode::Binary {
                op,
                lhs: remap[usize::from(lhs.0)],
                rhs: remap[usize::from(rhs.0)],
            },
            ExprNode::Select {
                cond,
                then_val,
                else_val,
            } => ExprNode::Select {
                cond: remap[usize::from(cond.0)],
                then_val: remap[usize::from(then_val.0)],
                else_val: remap[usize::from(else_val.0)],
            },
            ExprNode::Cast { operand, to } => ExprNode::Cast {
                operand: remap[usize::from(operand.0)],
                to,
            },
            other => other,
        };
        compact.push(remapped);
    }
    ExprTree {
        nodes: compact,
        root: remap[usize::from(tree.root.0)],
    }
}
