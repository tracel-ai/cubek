//! Pure mathematical problem DAG ([`ProblemComposition`]) over one shared `Space`.

use std::collections::{HashMap, HashSet};

use cubecl::ir::ElemType;
use cubecl::tile::{Dimension, Semiring, Space};
use cubecl::tune::Work;
use cubek_std::expr::{ExprTree, ReductionAlgebra};
use cubek_std::routine::EstimatedProblem;

use crate::problem::{DimensionRole, DomainError, NodeId, ProblemNode, ValueId, ValueSpec};

/// A directed acyclic graph of elementary problems whose subspaces all live in one shared
/// [`Space`].
///
/// # Assumptions
///
/// External input and output values bound at launch match the dimensions, extents, and element
/// types recorded in `space` and `values`.
///
/// # Guarantees
///
/// [`validate`](Self::validate) accepts a composition if and only if it is acyclic, every
/// value's dimensions belong to `space`, no value is produced twice, and every expression tree is
/// well-formed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProblemComposition<E = ()> {
    pub space: Space,
    pub values: Vec<ValueSpec>,
    pub nodes: Vec<ProblemNode<E>>,
    pub scalar_count: u16,
}

impl<E> ProblemComposition<E> {
    /// Start an empty composition over one shared `space`.
    pub fn new(space: Space) -> Self {
        Self {
            space,
            values: Vec::new(),
            nodes: Vec::new(),
            scalar_count: 0,
        }
    }

    /// Declare an external input value on a subspace of `self.space`.
    pub fn add_input(&mut self, spec: ValueSpec) -> ValueId {
        let mut spec = spec;
        spec.is_input = true;
        let id = ValueId(self.values.len() as u16);
        self.values.push(spec);
        id
    }

    /// Mark an existing value as a caller-observed output.
    pub fn mark_output(&mut self, id: ValueId) {
        if let Some(spec) = self.values.get_mut(usize::from(id.0)) {
            spec.is_output = true;
        }
    }

    /// Append a [`ProblemNode::Map`] node producing a new value on `out_spec`.
    pub fn map(&mut self, inputs: Vec<ValueId>, expr: ExprTree, out_spec: ValueSpec) -> ValueId {
        let out = self.push_intermediate(out_spec);
        self.nodes.push(ProblemNode::Map { inputs, expr, out });
        out
    }

    /// Append a [`ProblemNode::Reduce`] node folding `input` along `dims` under `algebra`.
    pub fn reduce(
        &mut self,
        algebra: ReductionAlgebra,
        dims: Vec<Dimension>,
        input: ValueId,
        out_elem: ElemType,
    ) -> ValueId {
        let out_dims = self.value(input).dimensions_without(&dims);
        let out = self.push_intermediate(ValueSpec::intermediate(out_dims, out_elem));
        self.nodes.push(ProblemNode::Reduce {
            algebra,
            dims,
            input,
            auxiliary: None,
            out,
        });
        out
    }

    /// Append a [`ProblemNode::Contract`] node contracting `lhs` and `rhs` along `dims`.
    pub fn contract(
        &mut self,
        semiring: Semiring,
        dims: Vec<Dimension>,
        lhs: ValueId,
        rhs: ValueId,
        out_elem: ElemType,
    ) -> ValueId {
        let mut out_dims = self.value(lhs).dimensions_without(&dims);
        for &d in &self.value(rhs).dimensions {
            if !dims.contains(&d) && !out_dims.contains(&d) {
                out_dims.push(d);
            }
        }
        let out = self.push_intermediate(ValueSpec::intermediate(out_dims, out_elem));
        self.nodes.push(ProblemNode::Contract {
            semiring,
            dims,
            lhs,
            rhs,
            out,
        });
        out
    }

    /// Append a [`ProblemNode::Scan`] node scanning `input` along `dim` under `algebra`.
    pub fn scan(
        &mut self,
        algebra: ReductionAlgebra,
        dim: Dimension,
        inclusive: bool,
        input: ValueId,
        out_elem: ElemType,
    ) -> ValueId {
        let out_dims = self.value(input).dimensions.clone();
        let out = self.push_intermediate(ValueSpec::intermediate(out_dims, out_elem));
        self.nodes.push(ProblemNode::Scan {
            algebra,
            dim,
            inclusive,
            input,
            out,
        });
        out
    }

    /// Append a [`ProblemNode::Scatter`] node scattering `input` into `out_spec`.
    pub fn scatter(
        &mut self,
        algebra: ReductionAlgebra,
        index: ExprTree,
        index_inputs: Vec<ValueId>,
        input: ValueId,
        out_spec: ValueSpec,
    ) -> ValueId {
        let out = self.push_intermediate(out_spec);
        self.nodes.push(ProblemNode::Scatter {
            algebra,
            index,
            index_inputs,
            input,
            out,
        });
        out
    }

    /// Append a [`ProblemNode::Extension`] domain-transform node.
    pub fn extension(
        &mut self,
        inputs: Vec<ValueId>,
        output_specs: Vec<ValueSpec>,
        payload: E,
    ) -> Vec<ValueId> {
        let outputs: Vec<ValueId> = output_specs
            .into_iter()
            .map(|spec| self.push_intermediate(spec))
            .collect();
        self.nodes.push(ProblemNode::Extension {
            inputs,
            outputs: outputs.clone(),
            payload,
        });
        outputs
    }

    /// Borrow the specification of `id`.
    pub fn value(&self, id: ValueId) -> &ValueSpec {
        &self.values[usize::from(id.0)]
    }

    /// Input value identifiers declared on this composition.
    pub fn inputs(&self) -> Vec<ValueId> {
        self.values
            .iter()
            .enumerate()
            .filter(|(_, v)| v.is_input)
            .map(|(i, _)| ValueId(i as u16))
            .collect()
    }

    /// Caller-observed output value identifiers declared on this composition.
    pub fn outputs(&self) -> Vec<ValueId> {
        self.values
            .iter()
            .enumerate()
            .filter(|(_, v)| v.is_output)
            .map(|(i, _)| ValueId(i as u16))
            .collect()
    }

    /// Classify every dimension in `self.space` into its structural [`DimensionRole`].
    pub fn dimension_roles(&self) -> Vec<(Dimension, DimensionRole)> {
        let mut reduced = HashSet::new();
        let mut roles = HashSet::new();
        for node in &self.nodes {
            for &d in node.reduced_dims() {
                reduced.insert(d);
            }
            if let ProblemNode::Map { expr, .. } = node {
                for expr_node in &expr.nodes {
                    if let cubek_std::expr::ExprNode::Restrict { dimension, .. } = *expr_node {
                        roles.insert(dimension);
                    }
                }
            }
            if let ProblemNode::Extension {
                inputs, outputs, ..
            } = node
            {
                let out_dims: HashSet<Dimension> = outputs
                    .iter()
                    .flat_map(|&oid| self.value(oid).dimensions.iter().copied())
                    .collect();
                for &iid in inputs {
                    for &d in &self.value(iid).dimensions {
                        if !out_dims.contains(&d) {
                            reduced.insert(d);
                        }
                    }
                }
            }
        }
        for spec in &self.values {
            if let Some(d) = spec.role_dimension {
                roles.insert(d);
            }
        }
        (0..self.space.rank())
            .map(|i| {
                let d = self.space.dimension_at(i);
                let role = if roles.contains(&d) {
                    DimensionRole::Role
                } else if reduced.contains(&d) {
                    DimensionRole::Reduced
                } else {
                    DimensionRole::Parallel
                };
                (d, role)
            })
            .collect()
    }

    /// Validate all structural preconditions of this composition.
    ///
    /// # Errors
    ///
    /// Returns the first [`DomainError`] violating acyclicity, subspace membership, single
    /// assignment, or expression validity.
    pub fn validate(&self) -> Result<(), DomainError> {
        let space_dims: HashSet<Dimension> = (0..self.space.rank())
            .map(|i| self.space.dimension_at(i))
            .collect();

        for (i, spec) in self.values.iter().enumerate() {
            let vid = ValueId(i as u16);
            for &d in &spec.dimensions {
                if !space_dims.contains(&d) {
                    return Err(DomainError::DimensionOutsideSpace(d, vid));
                }
            }
        }

        if !self.values.iter().any(|v| v.is_output) {
            return Err(DomainError::NoOutputs);
        }

        let mut producer: HashMap<ValueId, NodeId> = HashMap::new();
        for (i, node) in self.nodes.iter().enumerate() {
            let nid = NodeId(i as u16);
            for input in node.input_ids() {
                if usize::from(input.0) >= self.values.len() {
                    return Err(DomainError::UnknownValue(input));
                }
            }
            for &d in node.reduced_dims() {
                if !space_dims.contains(&d) {
                    return Err(DomainError::ReducedDimensionOutsideSpace(d, nid));
                }
            }
            if let ProblemNode::Map { expr, .. } | ProblemNode::Scatter { index: expr, .. } = node
                && !expr.is_valid()
            {
                return Err(DomainError::InvalidExpr(nid));
            }
            for out in node.output_ids() {
                if usize::from(out.0) >= self.values.len() {
                    return Err(DomainError::UnknownValue(out));
                }
                if self.values[usize::from(out.0)].is_input {
                    return Err(DomainError::WriteToInput(nid, out));
                }
                if producer.insert(out, nid).is_some() {
                    return Err(DomainError::DuplicateProducer(out));
                }
            }
        }

        // Cycle check via topological order (Kahn's algorithm).
        let n = self.nodes.len();
        let mut indegree = vec![0usize; n];
        let mut adj = vec![Vec::new(); n];
        for (i, node) in self.nodes.iter().enumerate() {
            let mut seen_deps = HashSet::new();
            for input in node.input_ids() {
                if let Some(&dep) = producer.get(&input)
                    && seen_deps.insert(dep)
                {
                    adj[usize::from(dep.0)].push(i);
                    indegree[i] += 1;
                }
            }
        }
        let mut queue: Vec<usize> = (0..n).filter(|&i| indegree[i] == 0).collect();
        let mut visited = 0usize;
        while let Some(u) = queue.pop() {
            visited += 1;
            for &v in &adj[u] {
                indegree[v] -= 1;
                if indegree[v] == 0 {
                    queue.push(v);
                }
            }
        }
        if visited != n {
            let cyclic = (0..n)
                .find(|&i| indegree[i] > 0)
                .map(|i| NodeId(i as u16))
                .expect("at least one node should remain in a cycle");
            return Err(DomainError::Cycle(cyclic));
        }

        Ok(())
    }

    fn push_intermediate(&mut self, mut spec: ValueSpec) -> ValueId {
        spec.is_input = false;
        let id = ValueId(self.values.len() as u16);
        self.values.push(spec);
        id
    }
}

impl ValueSpec {
    fn dimensions_without(&self, excluded: &[Dimension]) -> Vec<Dimension> {
        self.dimensions
            .iter()
            .copied()
            .filter(|d| !excluded.contains(d))
            .collect()
    }
}

impl<E: Clone + core::fmt::Debug> EstimatedProblem for ProblemComposition<E> {
    fn demand(&self) -> Work {
        let mut flops = 0u64;
        for node in &self.nodes {
            match node {
                ProblemNode::Contract { dims, lhs, rhs, .. } => {
                    let mut all_dims = self.value(*lhs).dimensions.clone();
                    for &d in &self.value(*rhs).dimensions {
                        if !all_dims.contains(&d) {
                            all_dims.push(d);
                        }
                    }
                    let cells: u64 = all_dims
                        .iter()
                        .map(|&d| self.space.extent(d) as u64)
                        .product();
                    let _ = dims;
                    flops = flops.saturating_add(cells.saturating_mul(2));
                }
                ProblemNode::Reduce { input, .. } | ProblemNode::Scan { input, .. } => {
                    let cells: u64 = self
                        .value(*input)
                        .dimensions
                        .iter()
                        .map(|&d| self.space.extent(d) as u64)
                        .product();
                    flops = flops.saturating_add(cells);
                }
                ProblemNode::Map { expr, out, .. } => {
                    let cells: u64 = self
                        .value(*out)
                        .dimensions
                        .iter()
                        .map(|&d| self.space.extent(d) as u64)
                        .product();
                    flops = flops.saturating_add(cells.saturating_mul(expr.nodes.len() as u64));
                }
                ProblemNode::Scatter { input, .. } => {
                    let cells: u64 = self
                        .value(*input)
                        .dimensions
                        .iter()
                        .map(|&d| self.space.extent(d) as u64)
                        .product();
                    flops = flops.saturating_add(cells);
                }
                ProblemNode::Extension { .. } => {}
            }
        }
        let mut bytes = 0u64;
        for spec in &self.values {
            if spec.is_input || spec.is_output {
                let cells: u64 = spec
                    .dimensions
                    .iter()
                    .map(|&d| self.space.extent(d) as u64)
                    .product();
                bytes = bytes.saturating_add(cells.saturating_mul(spec.elem.size() as u64));
            }
        }
        Work {
            compute_ops: flops as usize,
            bytes: bytes as usize,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::{ElemType, FloatKind};

    const M: Dimension = Dimension(0);
    const K: Dimension = Dimension(1);
    const H: Dimension = Dimension(2);
    const N: Dimension = Dimension(3);

    #[test]
    fn swiglu_ffn_composition_validates_and_classifies_dims() {
        let f16 = ElemType::Float(FloatKind::F16);
        let space = Space::new(&[(M, 16), (K, 64), (H, 128), (N, 64)]);
        let mut g: ProblemComposition = ProblemComposition::new(space);
        let x = g.add_input(ValueSpec::input(vec![M, K], f16));
        let w_gate = g.add_input(ValueSpec::input(vec![K, H], f16));
        let w_up = g.add_input(ValueSpec::input(vec![K, H], f16));
        let w_down = g.add_input(ValueSpec::input(vec![H, N], f16));

        let gate = g.contract(Semiring::SumProd, vec![K], x, w_gate, f16);
        let up = g.contract(Semiring::SumProd, vec![K], x, w_up, f16);
        let hidden = g.map(
            vec![gate, up],
            ExprTree::swiglu(),
            ValueSpec::intermediate(vec![M, H], f16),
        );
        let out = g.contract(Semiring::SumProd, vec![H], hidden, w_down, f16);
        g.mark_output(out);

        assert_eq!(g.validate(), Ok(()));
        let roles: HashMap<Dimension, DimensionRole> = g.dimension_roles().into_iter().collect();
        assert_eq!(roles[&M], DimensionRole::Parallel);
        assert_eq!(roles[&N], DimensionRole::Parallel);
        assert_eq!(roles[&K], DimensionRole::Reduced);
        assert_eq!(roles[&H], DimensionRole::Reduced);
    }

    #[test]
    fn rejects_dimension_outside_shared_space() {
        let f32_ty = ElemType::Float(FloatKind::F32);
        let space = Space::new(&[(M, 8), (K, 8)]);
        let mut g: ProblemComposition = ProblemComposition::new(space);
        let a = g.add_input(ValueSpec::input(vec![M, H], f32_ty));
        let out = g.map(
            vec![a],
            ExprTree::identity(),
            ValueSpec::intermediate(vec![M, K], f32_ty),
        );
        g.mark_output(out);
        assert_eq!(g.validate(), Err(DomainError::DimensionOutsideSpace(H, a)));
    }
}
