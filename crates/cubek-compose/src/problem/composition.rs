//! Pure, mechanism-free DAG of elementary problems ([`ProblemComposition`]).

use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::{Dimension, Semiring, Space};
use cubek_std::algebra::Algebra;
use cubek_std::layout::ColumnRoles;
use cubek_std::operand::{NodeId, OperandSpec, ProjectionKind, TensorId};

use crate::planning::{ProblemCompositionParts, ProblemNode};

use super::{DomainTransformKind, ElementaryProblem, MapOp};

/// Directed acyclic graph of elementary problem nodes defined over subspaces of one shared
/// [`Space`].
///
/// Holds no hardware capabilities, partitioning, scopes, or memory-placement choices.
///
/// # Assumptions
///
/// - The composition holds at most `u16::MAX` operands and at most `u16::MAX` nodes.
/// - Every [`TensorId`] passed to a builder method was returned by an earlier call on the same
///   composition.
/// - Every [`Dimension`] supplied to builder methods belongs to the composition's [`Space`].
///
/// # Guarantees
///
/// - Identifiers assigned to operands and nodes are unique and increase in insertion order as
///   methods append them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProblemComposition {
    /// Shared coordinate space containing every operand and node subspace.
    space: Space,
    /// Table of operands participating in the composition. Keyed Usage (by id) and Arrival Usage.
    operands: Vec<OperandSpec>,
    /// Elementary problem nodes forming the DAG. Arrival Usage.
    nodes: Vec<ProblemNode>,
    /// External input operands supplied by the caller. Membership Usage and Arrival Usage.
    inputs: Vec<TensorId>,
    /// External output operands produced for the caller. Membership Usage and Arrival Usage.
    outputs: Vec<TensorId>,
    /// Dimensions whose extents vary at runtime. Membership Usage and Arrival Usage.
    dynamic_dims: Vec<Dimension>,
}

impl ProblemComposition {
    /// Creates an empty composition over `space`.
    pub fn new(space: Space) -> Self {
        Self {
            space,
            operands: Vec::new(),
            nodes: Vec::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            dynamic_dims: Vec::new(),
        }
    }

    /// Marks `dims` as having extents that vary at runtime, ignoring duplicates.
    pub fn dynamic(&mut self, dims: &[Dimension]) -> &mut Self {
        push_unique(&mut self.dynamic_dims, dims);
        self
    }

    /// Declares an external input tensor over `dims`.
    ///
    /// # Panics
    ///
    /// Panics if the operand capacity assumption (`u16::MAX`) is exceeded.
    pub fn input(&mut self, dims: &[Dimension]) -> TensorId {
        let id = self.alloc_operand(dims.to_vec());
        self.inputs.push(id);
        id
    }

    /// Declares a scalar external input leaf.
    ///
    /// # Panics
    ///
    /// Panics if the operand capacity assumption (`u16::MAX`) is exceeded.
    pub fn scalar(&mut self) -> TensorId {
        self.input(&[])
    }

    /// Sets the [`ColumnRoles`] carried by operand `id`.
    ///
    /// # Panics
    ///
    /// Panics if `id` violates the assumption that it was created by this composition.
    pub fn set_roles(&mut self, id: TensorId, roles: ColumnRoles) -> &mut Self {
        self.operand_mut(id).roles = roles;
        self
    }

    /// Sets the coordinate-to-buffer [`ProjectionKind`] of operand `id`.
    ///
    /// # Panics
    ///
    /// Panics if `id` violates the assumption that it was created by this composition.
    pub fn set_projection(&mut self, id: TensorId, projection: ProjectionKind) -> &mut Self {
        self.operand_mut(id).projection = projection;
        self
    }

    /// Appends a pointwise [`MapOp`] node over the first-seen union of `inputs`' dimensions.
    ///
    /// For [`MapOp::Restrict`], the output drops `dim`; otherwise it keeps the full subspace.
    ///
    /// # Panics
    ///
    /// Panics if any id in `inputs` was not created by this composition, or if the operand or node
    /// capacity assumption (`u16::MAX`) is exceeded.
    pub fn map(&mut self, op: MapOp, inputs: &[TensorId]) -> TensorId {
        let (subspace_dims, out_dims) = map_dims(&self.operands, op, inputs);
        self.push_map(op, inputs, out_dims, subspace_dims)
    }

    /// Appends a [`MapOp::Restrict`] node fixing `dim` at `index` on `input`.
    ///
    /// # Panics
    ///
    /// Panics if `input` was not created by this composition, or if the operand or node capacity
    /// assumption (`u16::MAX`) is exceeded.
    pub fn restrict(&mut self, input: TensorId, dim: Dimension, index: usize) -> TensorId {
        self.map(MapOp::Restrict { dim, index }, &[input])
    }

    /// Appends a pointwise [`MapOp`] node with explicit output dimensions `out_dims` (for example,
    /// nullary fills such as [`MapOp::Zero`]).
    ///
    /// # Panics
    ///
    /// Panics if any id in `inputs` was not created by this composition, or if the operand or node
    /// capacity assumption (`u16::MAX`) is exceeded.
    pub fn map_into(&mut self, op: MapOp, inputs: &[TensorId], out_dims: &[Dimension]) -> TensorId {
        let subspace_dims = union_dims(&self.operands, inputs, out_dims);
        self.push_map(op, inputs, out_dims.to_vec(), subspace_dims)
    }

    /// Appends a reduction of `input` along `dims` under `algebra`.
    ///
    /// Streaming-bridge algebras such as [`Algebra::OnlineSoftmax`] retain `input`'s dimensions on
    /// the output; all other algebras drop `dims` (becoming a scalar when none remain).
    ///
    /// # Panics
    ///
    /// Panics if `input` was not created by this composition, or if the operand or node capacity
    /// assumption (`u16::MAX`) is exceeded.
    pub fn reduce(
        &mut self,
        input: TensorId,
        algebra: impl Into<Algebra>,
        dims: &[Dimension],
    ) -> TensorId {
        let algebra = algebra.into();
        let out_dims = reduce_output_dims(&self.operands, input, algebra, dims);
        self.reduce_into(input, algebra, dims, &out_dims, None)
    }

    /// Appends a reduction of `input` along `dims` with explicit output dimensions `out_dims` (for
    /// example, top-`k` reductions carrying a slot axis).
    ///
    /// # Panics
    ///
    /// Panics if `input` was not created by this composition, or if the operand or node capacity
    /// assumption (`u16::MAX`) is exceeded.
    pub fn reduce_into(
        &mut self,
        input: TensorId,
        algebra: impl Into<Algebra>,
        dims: &[Dimension],
        out_dims: &[Dimension],
        runtime_k: Option<TensorId>,
    ) -> TensorId {
        let out = self.alloc_operand(out_dims.to_vec());
        self.push_reduce(input, algebra.into(), dims, out_dims, vec![out], runtime_k);
        out
    }

    /// Appends a two-output reduction of `input` along `dims` producing `(values, indices)` over
    /// `out_dims`.
    ///
    /// # Panics
    ///
    /// Panics if `input` was not created by this composition, or if the operand or node capacity
    /// assumption (`u16::MAX`) is exceeded.
    pub fn reduce_indexed(
        &mut self,
        input: TensorId,
        algebra: impl Into<Algebra>,
        dims: &[Dimension],
        out_dims: &[Dimension],
        runtime_k: Option<TensorId>,
    ) -> (TensorId, TensorId) {
        let values = self.alloc_operand(out_dims.to_vec());
        let indices = self.alloc_operand(out_dims.to_vec());
        self.push_reduce(
            input,
            algebra.into(),
            dims,
            out_dims,
            vec![values, indices],
            runtime_k,
        );
        (values, indices)
    }

    /// Appends a contraction of `lhs` and `rhs` along `dims` under `semiring`.
    ///
    /// The output dimensions are the first-seen union of `lhs` and `rhs` dimensions with `dims`
    /// removed.
    ///
    /// # Panics
    ///
    /// Panics if `lhs` or `rhs` was not created by this composition, or if the operand or node
    /// capacity assumption (`u16::MAX`) is exceeded.
    pub fn contract(
        &mut self,
        lhs: TensorId,
        rhs: TensorId,
        semiring: Semiring,
        dims: &[Dimension],
    ) -> TensorId {
        let (subspace_dims, out_dims) = contract_dims(&self.operands, lhs, rhs, dims);
        let out = self.alloc_operand(out_dims);
        self.push_node(
            ElementaryProblem::Contract {
                semiring,
                dims: dims.to_vec(),
                accum_elem: ElemType::Float(FloatKind::F32),
            },
            vec![lhs, rhs],
            vec![out],
            subspace_dims,
        );
        out
    }

    /// Appends a single-output irreducible domain transform node over `out_dims`.
    ///
    /// # Panics
    ///
    /// Panics if any id in `inputs` was not created by this composition, or if the operand or node
    /// capacity assumption (`u16::MAX`) is exceeded.
    pub fn domain_transform(
        &mut self,
        kind: DomainTransformKind,
        inputs: &[TensorId],
        out_dims: &[Dimension],
    ) -> TensorId {
        let out = self.alloc_operand(out_dims.to_vec());
        self.push_domain_transform(kind, inputs, out_dims, vec![out]);
        out
    }

    /// Appends a two-output irreducible domain transform node over `out_dims` (for example,
    /// planar complex `(real, imag)` outputs).
    ///
    /// # Panics
    ///
    /// Panics if any id in `inputs` was not created by this composition, or if the operand or node
    /// capacity assumption (`u16::MAX`) is exceeded.
    pub fn domain_transform_pair(
        &mut self,
        kind: DomainTransformKind,
        inputs: &[TensorId],
        out_dims: &[Dimension],
    ) -> (TensorId, TensorId) {
        let out0 = self.alloc_operand(out_dims.to_vec());
        let out1 = self.alloc_operand(out_dims.to_vec());
        self.push_domain_transform(kind, inputs, out_dims, vec![out0, out1]);
        (out0, out1)
    }

    /// Marks `id` as an external output of this composition.
    pub fn output(&mut self, id: TensorId) -> &mut Self {
        self.outputs.push(id);
        self
    }

    /// Shared coordinate space containing every operand and node subspace.
    pub fn space(&self) -> &Space {
        &self.space
    }

    /// External input operands supplied by the caller.
    pub fn inputs(&self) -> &[TensorId] {
        &self.inputs
    }

    /// External output operands produced for the caller.
    pub fn outputs(&self) -> &[TensorId] {
        &self.outputs
    }

    /// Dimensions whose extents vary at runtime.
    pub fn dynamic_dims(&self) -> &[Dimension] {
        &self.dynamic_dims
    }

    /// Number of elementary problem nodes in this composition.
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Number of declared operands (inputs, intermediates, and outputs) in this composition.
    pub fn operand_count(&self) -> usize {
        self.operands.len()
    }
}

impl ProblemComposition {
    /// Assembles a composition directly from its owned internal parts without validation.
    pub(crate) fn from_parts(parts: ProblemCompositionParts) -> Self {
        Self {
            space: parts.space,
            operands: parts.operands,
            nodes: parts.nodes,
            inputs: parts.inputs,
            outputs: parts.outputs,
            dynamic_dims: parts.dynamic_dims,
        }
    }

    /// Consumes this composition and returns its owned internal parts.
    pub(crate) fn into_parts(self) -> ProblemCompositionParts {
        ProblemCompositionParts {
            space: self.space,
            operands: self.operands,
            nodes: self.nodes,
            inputs: self.inputs,
            outputs: self.outputs,
            dynamic_dims: self.dynamic_dims,
        }
    }

    /// Declared operands participating in the composition.
    pub(crate) fn operands(&self) -> &[OperandSpec] {
        &self.operands
    }

    /// Elementary problem nodes forming the DAG.
    pub(crate) fn nodes(&self) -> &[ProblemNode] {
        &self.nodes
    }

    fn alloc_operand(&mut self, dims: Vec<Dimension>) -> TensorId {
        let spec = next_operand_spec(self.operands.len(), dims);
        let id = spec.id;
        self.operands.push(spec);
        id
    }

    fn push_map(
        &mut self,
        op: MapOp,
        inputs: &[TensorId],
        out_dims: Vec<Dimension>,
        subspace_dims: Vec<Dimension>,
    ) -> TensorId {
        let out = self.alloc_operand(out_dims);
        self.push_node(
            ElementaryProblem::Map(op),
            inputs.to_vec(),
            vec![out],
            subspace_dims,
        );
        out
    }

    fn push_reduce(
        &mut self,
        input: TensorId,
        algebra: Algebra,
        dims: &[Dimension],
        out_dims: &[Dimension],
        outputs: Vec<TensorId>,
        runtime_k: Option<TensorId>,
    ) {
        let subspace_dims = union_dims(&self.operands, &[input], out_dims);
        self.push_node(
            ElementaryProblem::Reduce {
                algebra,
                dims: dims.to_vec(),
                runtime_k_input: runtime_k,
            },
            vec![input],
            outputs,
            subspace_dims,
        );
    }

    fn push_domain_transform(
        &mut self,
        kind: DomainTransformKind,
        inputs: &[TensorId],
        out_dims: &[Dimension],
        outputs: Vec<TensorId>,
    ) {
        let subspace_dims = union_dims(&self.operands, inputs, out_dims);
        self.push_node(
            ElementaryProblem::DomainTransform(kind),
            inputs.to_vec(),
            outputs,
            subspace_dims,
        );
    }

    fn push_node(
        &mut self,
        problem: ElementaryProblem,
        inputs: Vec<TensorId>,
        outputs: Vec<TensorId>,
        subspace_dims: Vec<Dimension>,
    ) {
        let node = next_problem_node(self.nodes.len(), problem, inputs, outputs, subspace_dims);
        self.nodes.push(node);
    }

    fn operand_mut(&mut self, id: TensorId) -> &mut OperandSpec {
        find_operand_mut(&mut self.operands, id)
    }
}

fn next_operand_spec(index: usize, dims: Vec<Dimension>) -> OperandSpec {
    let raw = u16::try_from(index).expect("composition operand count exceeds u16::MAX");
    let is_scalar = dims.is_empty();
    OperandSpec {
        id: TensorId::new(raw),
        dims,
        projection: ProjectionKind::Direct,
        roles: ColumnRoles::Single,
        is_scalar,
    }
}

fn next_problem_node(
    index: usize,
    problem: ElementaryProblem,
    inputs: Vec<TensorId>,
    outputs: Vec<TensorId>,
    subspace_dims: Vec<Dimension>,
) -> ProblemNode {
    let raw = u16::try_from(index).expect("composition node count exceeds u16::MAX");
    ProblemNode {
        id: NodeId::new(raw),
        problem,
        inputs,
        outputs,
        subspace_dims,
    }
}

fn operand_dims(operands: &[OperandSpec], id: TensorId) -> &[Dimension] {
    &operands
        .iter()
        .find(|spec| spec.id == id)
        .expect("unknown tensor id in ProblemComposition")
        .dims
}

fn find_operand_mut(operands: &mut [OperandSpec], id: TensorId) -> &mut OperandSpec {
    operands
        .iter_mut()
        .find(|spec| spec.id == id)
        .expect("unknown tensor id in ProblemComposition")
}

fn push_unique(target: &mut Vec<Dimension>, dims: &[Dimension]) {
    for &dim in dims {
        if !target.contains(&dim) {
            target.push(dim);
        }
    }
}

fn union_dims(operands: &[OperandSpec], ids: &[TensorId], extra: &[Dimension]) -> Vec<Dimension> {
    let mut out = Vec::new();
    for &id in ids {
        push_unique(&mut out, operand_dims(operands, id));
    }
    push_unique(&mut out, extra);
    out
}

fn filter_out_dims(dims: &[Dimension], excluded: &[Dimension]) -> Vec<Dimension> {
    dims.iter()
        .copied()
        .filter(|dim| !excluded.contains(dim))
        .collect()
}

fn map_dims(
    operands: &[OperandSpec],
    op: MapOp,
    inputs: &[TensorId],
) -> (Vec<Dimension>, Vec<Dimension>) {
    let subspace_dims = union_dims(operands, inputs, &[]);
    let mut out_dims = subspace_dims.clone();
    if let MapOp::Restrict { dim, .. } = op {
        out_dims.retain(|&candidate| candidate != dim);
    }
    (subspace_dims, out_dims)
}

fn reduce_output_dims(
    operands: &[OperandSpec],
    input: TensorId,
    algebra: Algebra,
    dims: &[Dimension],
) -> Vec<Dimension> {
    let in_dims = operand_dims(operands, input);
    if algebra.is_streaming_bridge() {
        return in_dims.to_vec();
    }
    filter_out_dims(in_dims, dims)
}

fn contract_dims(
    operands: &[OperandSpec],
    lhs: TensorId,
    rhs: TensorId,
    dims: &[Dimension],
) -> (Vec<Dimension>, Vec<Dimension>) {
    let subspace_dims = union_dims(operands, &[lhs, rhs], &[]);
    let out_dims = filter_out_dims(&subspace_dims, dims);
    (subspace_dims, out_dims)
}

#[cfg(test)]
mod tests {
    use cubecl::tile::{Dimension, Monoid, Semiring, Space};
    use cubek_std::algebra::Algebra;
    use cubek_std::layout::ColumnRoles;
    use cubek_std::operand::{ProjectionKind, TensorId};

    use super::ProblemComposition;
    use crate::problem::MapOp;

    const M: Dimension = Dimension(0);
    const N: Dimension = Dimension(1);
    const K: Dimension = Dimension(2);
    const S: Dimension = Dimension(3);

    #[test]
    fn builder_infers_dims_ids_and_scalars() {
        let mut pc = ProblemComposition::new(Space::new(&[(M, 4), (N, 8), (K, 16), (S, 2)]));
        let lhs = pc.input(&[K, M]);
        let rhs = pc.input(&[N, K]);
        let eps = pc.scalar();
        pc.set_roles(rhs, ColumnRoles::Pairs);
        pc.set_projection(
            rhs,
            ProjectionKind::windowed(vec![1, 1], vec![1, 1], vec![0, 0]),
        );
        let prod = pc.contract(lhs, rhs, Semiring::SumProd, &[K]);
        let probs = pc.reduce(prod, Algebra::OnlineSoftmax, &[N]);
        let total = pc.reduce(probs, Monoid::Sum, &[M, N]);
        let inv = pc.map(MapOp::RsqrtEps, &[total, eps]);
        let zero = pc.map_into(MapOp::Zero, &[], &[M, N]);
        pc.output(inv).output(zero);
        pc.dynamic(&[M, M, N]);

        assert_eq!(lhs, TensorId::new(0));
        assert_eq!(pc.operand_count(), 8);
        assert_eq!(pc.node_count(), 5);
        assert_eq!(pc.dynamic_dims(), &[M, N]);
        assert_eq!(pc.operands[prod.index()].dims, vec![M, N]);
        assert_eq!(pc.operands[probs.index()].dims, vec![M, N]);
        assert!(pc.operands[total.index()].is_scalar);
        assert!(pc.operands[total.index()].dims.is_empty());
        assert_eq!(pc.operands[zero.index()].dims, vec![M, N]);
        assert_eq!(pc.nodes[4].subspace_dims, vec![M, N]);
    }

    #[test]
    fn builder_handles_restrict_and_indexed_reduce() {
        let mut pc = ProblemComposition::new(Space::new(&[(M, 4), (S, 2), (N, 8), (K, 16)]));
        let x = pc.input(&[M, S, N]);
        let gate = pc.restrict(x, S, 0);
        let up = pc.restrict(x, S, 1);
        let silu = pc.map(MapOp::Silu, &[gate]);
        let gated = pc.map(MapOp::Mul, &[silu, up]);
        let (vals, idx) = pc.reduce_indexed(gated, Algebra::TopK, &[N], &[M, S], None);
        pc.output(vals).output(idx);

        assert_eq!(pc.operands[gate.index()].dims, vec![M, N]);
        assert_eq!(pc.nodes[0].subspace_dims, vec![M, S, N]);
        assert_eq!(pc.operands[gated.index()].dims, vec![M, N]);
        assert_eq!(pc.operands[vals.index()].dims, vec![M, S]);
        assert_eq!(pc.operands[idx.index()].dims, vec![M, S]);
        assert_eq!(pc.nodes[4].subspace_dims, vec![M, N, S]);
    }

    #[test]
    #[should_panic(expected = "unknown tensor id")]
    fn set_roles_rejects_unknown_tensor_id() {
        let mut pc = ProblemComposition::new(Space::new(&[(M, 4)]));
        pc.set_roles(TensorId::new(9), ColumnRoles::Pairs);
    }
}
