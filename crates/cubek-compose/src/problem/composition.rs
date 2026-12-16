//! Pure mathematical [`ProblemComposition`] Data Struct with full domain validation,
//! dimension-role inference, and analytical demand accounting.

use cubecl::tile::{Dimension, Space};
use cubecl::tune::Work;
use cubek_std::expr::{ExprNode, ExprTree, ReductionAlgebra};

use crate::plan::ProblemFormats;
use crate::problem::{
    CompositionBuilder, DimensionRole, DomainError, NodeId, ProblemNode, ValueId, ValueSpec,
};

/// Declarative mathematical problem over one shared [`Space`]: pure data holding value
/// specifications, input/output lists, and topologically ordered [`ProblemNode`]s.
///
/// # Assumptions
///
/// Constructed through [`CompositionBuilder`] or validated with [`ProblemComposition::validate`].
///
/// # Guarantees
///
/// A validated [`ProblemComposition`] has unique producers, topologically ordered nodes, valid
/// expression/dimension references, disjoint inputs and outputs, and at least one output.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ProblemComposition<E = ()> {
    /// Shared mathematical problem space holding extents for all dimensions.
    pub space: Space,
    /// Value specifications indexed by [`ValueId`] (Position Usage and Arrival Usage).
    pub values: Vec<ValueSpec>,
    /// External input value identifiers in caller argument order (Position Usage and Arrival Usage).
    pub inputs: Vec<ValueId>,
    /// Caller-observed output value identifiers in caller argument order (Position Usage and Arrival Usage).
    pub outputs: Vec<ValueId>,
    /// Topologically ordered elementary nodes (Position Usage and Arrival Usage).
    pub nodes: Vec<ProblemNode<E>>,
    /// Number of runtime scalar parameters referenced by `ExprNode::Scalar`.
    pub scalar_count: u16,
}

impl<E> ProblemComposition<E> {
    /// Start an incremental [`CompositionBuilder`] over `space`.
    pub fn builder(space: Space) -> CompositionBuilder<E> {
        CompositionBuilder::new(space)
    }

    /// Borrow the [`ValueSpec`] of `id`.
    ///
    /// # Assumptions
    ///
    /// `id` is a valid index into `self.values`.
    ///
    /// # Panics
    ///
    /// Panics if `id` is out of bounds.
    pub fn value(&self, id: ValueId) -> &ValueSpec {
        &self.values[usize::from(id.0)]
    }

    /// External input value identifiers in declaration order.
    pub fn inputs(&self) -> &[ValueId] {
        &self.inputs
    }

    /// Caller-observed output value identifiers in declaration order.
    pub fn outputs(&self) -> &[ValueId] {
        &self.outputs
    }

    /// Whether `id` is an external input.
    pub fn is_input(&self, id: ValueId) -> bool {
        self.inputs.contains(&id)
    }

    /// Whether `id` is a caller-observed output.
    pub fn is_output(&self, id: ValueId) -> bool {
        self.outputs.contains(&id)
    }

    /// Infer the [`DimensionRole`] (`Parallel`, `Reduced`, or `Role`) of every dimension in `space`.
    pub fn dimension_roles(&self) -> Vec<(Dimension, DimensionRole)> {
        let mut reduced = Vec::new();
        let mut restricted = Vec::new();
        for node in &self.nodes {
            collect_node_dim_roles(node, &self.values, &mut reduced, &mut restricted);
        }
        (0..self.space.rank())
            .map(|i| {
                let dim = self.space.dimension_at(i);
                (dim, classify_dimension(dim, &reduced, &restricted))
            })
            .collect()
    }

    /// Validate all structural invariants of this composition.
    ///
    /// # Errors
    ///
    /// Returns [`DomainError`] describing the first violated invariant.
    pub fn validate(&self) -> Result<(), DomainError> {
        self.validate_values()?;
        self.validate_io()?;
        self.validate_nodes_and_order()
    }

    /// Minimum compute operations required by this pure-math composition.
    pub fn compute_ops(&self) -> usize {
        self.nodes
            .iter()
            .map(|node| node_compute_ops(node, &self.space, &self.values))
            .sum()
    }

    /// Minimum compute operations and external bytes required by this composition under `formats`.
    pub fn demand(&self, formats: &ProblemFormats) -> Work {
        let compute_ops = self.compute_ops();
        let in_bytes: usize = self
            .inputs
            .iter()
            .enumerate()
            .map(|(i, &id)| {
                let elem = formats.inputs.get(i).copied().unwrap_or(formats.accum);
                self.values[usize::from(id.0)].byte_count(&self.space, elem)
            })
            .sum();
        let out_bytes: usize = self
            .outputs
            .iter()
            .enumerate()
            .map(|(i, &id)| {
                let elem = formats.outputs.get(i).copied().unwrap_or(formats.accum);
                self.values[usize::from(id.0)].byte_count(&self.space, elem)
            })
            .sum();
        Work {
            compute_ops,
            bytes: in_bytes + out_bytes,
        }
    }
}

impl<E> ProblemComposition<E> {
    fn validate_values(&self) -> Result<(), DomainError> {
        for i in 0..self.space.rank() {
            let dim = self.space.dimension_at(i);
            if self.space.extent(dim) == 0 {
                return Err(DomainError::ZeroExtent(dim));
            }
        }
        for (idx, spec) in self.values.iter().enumerate() {
            let vid = ValueId(idx as u16);
            validate_value_spec(vid, spec, &self.space)?;
        }
        Ok(())
    }

    fn validate_io(&self) -> Result<(), DomainError> {
        if self.outputs.is_empty() {
            return Err(DomainError::NoOutputs);
        }
        for &id in &self.inputs {
            self.check_value_exists(id)?;
        }
        for (idx, &id) in self.outputs.iter().enumerate() {
            self.check_value_exists(id)?;
            if self.inputs.contains(&id) {
                return Err(DomainError::ValueIsInputAndOutput(id));
            }
            if self.outputs[..idx].contains(&id) {
                return Err(DomainError::DuplicateOutput(id));
            }
        }
        Ok(())
    }

    fn validate_nodes_and_order(&self) -> Result<(), DomainError> {
        let mut produced = vec![false; self.values.len()];
        for &id in &self.inputs {
            produced[usize::from(id.0)] = true;
        }
        let mut written = vec![false; self.values.len()];

        for (node_idx, node) in self.nodes.iter().enumerate() {
            let nid = NodeId(node_idx as u16);
            self.validate_node(nid, node, &produced)?;
            for out in node.output_ids() {
                self.check_value_exists(*out)?;
                if self.inputs.contains(out) {
                    return Err(DomainError::WriteToInput(*out));
                }
                let slot = usize::from(out.0);
                if written[slot] {
                    return Err(DomainError::DuplicateProducer(*out));
                }
                written[slot] = true;
                produced[slot] = true;
            }
        }
        for &out in &self.outputs {
            if !produced[usize::from(out.0)] {
                return Err(DomainError::UnproducedValue(out));
            }
        }
        Ok(())
    }

    fn validate_node(
        &self,
        nid: NodeId,
        node: &ProblemNode<E>,
        produced: &[bool],
    ) -> Result<(), DomainError> {
        for input in node.input_ids() {
            self.check_value_exists(input)?;
            if !produced[usize::from(input.0)] {
                return Err(DomainError::NonTopologicalOrder(nid));
            }
        }
        match node {
            ProblemNode::Map { inputs, expr, .. } => {
                self.validate_expr(nid, expr, inputs)?;
            }
            ProblemNode::Reduce {
                algebra,
                dims,
                input,
                auxiliary,
                out,
            } => {
                self.validate_reduce_node(nid, *algebra, dims, *input, *auxiliary, *out)?;
            }
            ProblemNode::Contract {
                dims,
                lhs,
                rhs,
                out,
                ..
            } => {
                self.validate_contract_node(nid, dims, *lhs, *rhs, *out)?;
            }
            ProblemNode::Scan {
                dim, input, out, ..
            } => {
                self.validate_dim_in_value(nid, *dim, *input)?;
                if !self.value(*out).same_dimensions(self.value(*input)) {
                    return Err(DomainError::InvalidNodeDimension(nid, *dim));
                }
            }
            ProblemNode::Scatter {
                index,
                index_inputs,
                ..
            } => {
                self.validate_expr(nid, index, index_inputs)?;
            }
            ProblemNode::Extension { .. } => {}
        }
        Ok(())
    }

    fn validate_reduce_node(
        &self,
        nid: NodeId,
        algebra: ReductionAlgebra,
        dims: &[Dimension],
        input: ValueId,
        auxiliary: Option<ValueId>,
        out: ValueId,
    ) -> Result<(), DomainError> {
        if matches!(algebra, ReductionAlgebra::OnlineSoftmaxProduct) && auxiliary.is_none() {
            return Err(DomainError::MissingAuxiliaryValue(nid));
        }
        self.check_value_exists(out)?;
        for (idx, &dim) in dims.iter().enumerate() {
            self.validate_dim_in_value(nid, dim, input)?;
            if dims[..idx].contains(&dim) || self.value(out).dimensions.contains(&dim) {
                return Err(DomainError::InvalidNodeDimension(nid, dim));
            }
        }
        Ok(())
    }

    fn validate_contract_node(
        &self,
        nid: NodeId,
        dims: &[Dimension],
        lhs: ValueId,
        rhs: ValueId,
        out: ValueId,
    ) -> Result<(), DomainError> {
        self.check_value_exists(out)?;
        for (idx, &dim) in dims.iter().enumerate() {
            self.validate_dim_in_value(nid, dim, lhs)?;
            self.validate_dim_in_value(nid, dim, rhs)?;
            if dims[..idx].contains(&dim) || self.value(out).dimensions.contains(&dim) {
                return Err(DomainError::InvalidNodeDimension(nid, dim));
            }
        }
        Ok(())
    }

    fn validate_dim_in_value(
        &self,
        nid: NodeId,
        dim: Dimension,
        vid: ValueId,
    ) -> Result<(), DomainError> {
        if !self.space.contains(dim) || !self.value(vid).dimensions.contains(&dim) {
            return Err(DomainError::InvalidNodeDimension(nid, dim));
        }
        Ok(())
    }

    fn validate_expr(
        &self,
        nid: NodeId,
        expr: &ExprTree,
        inputs: &[ValueId],
    ) -> Result<(), DomainError> {
        if !expr.is_valid() {
            return Err(DomainError::InvalidExpr(nid));
        }
        for node in &expr.nodes {
            if !self.expr_node_refs_valid(node, inputs) {
                return Err(DomainError::InvalidExprReference(nid));
            }
        }
        Ok(())
    }

    fn expr_node_refs_valid(&self, node: &ExprNode, inputs: &[ValueId]) -> bool {
        match *node {
            ExprNode::Input(slot) => usize::from(slot.0) < inputs.len(),
            ExprNode::Restrict {
                input,
                dimension,
                index,
            } => self.restrict_ref_valid(input, dimension, index, inputs),
            ExprNode::Coord(dim) => self.space.contains(dim),
            ExprNode::Scalar(id) => id.0 < self.scalar_count,
            ExprNode::ConstantBits(_)
            | ExprNode::Unary { .. }
            | ExprNode::Binary { .. }
            | ExprNode::Select { .. }
            | ExprNode::Cast { .. } => true,
        }
    }

    fn restrict_ref_valid(
        &self,
        input: cubek_std::expr::ExprInput,
        dimension: Dimension,
        index: u32,
        inputs: &[ValueId],
    ) -> bool {
        let Some(&vid) = inputs.get(usize::from(input.0)) else {
            return false;
        };
        self.space.contains(dimension)
            && self.value(vid).dimensions.contains(&dimension)
            && (index as usize) < self.space.extent(dimension)
    }

    fn check_value_exists(&self, id: ValueId) -> Result<(), DomainError> {
        if usize::from(id.0) >= self.values.len() {
            return Err(DomainError::UnknownValue(id));
        }
        Ok(())
    }
}

fn validate_value_spec(vid: ValueId, spec: &ValueSpec, space: &Space) -> Result<(), DomainError> {
    for (idx, &dim) in spec.dimensions.iter().enumerate() {
        if !space.contains(dim) {
            return Err(DomainError::DimensionOutsideSpace(vid, dim));
        }
        if spec.dimensions[..idx].contains(&dim) {
            return Err(DomainError::DuplicateDimension(vid, dim));
        }
    }
    Ok(())
}

fn collect_node_dim_roles<E>(
    node: &ProblemNode<E>,
    values: &[ValueSpec],
    reduced: &mut Vec<Dimension>,
    restricted: &mut Vec<Dimension>,
) {
    for &dim in node.reduced_dims() {
        push_unique(reduced, dim);
    }
    if let ProblemNode::Map { expr, .. } | ProblemNode::Scatter { index: expr, .. } = node {
        collect_restricted_dims(expr, restricted);
    }
    if let ProblemNode::Scatter {
        index_inputs,
        input,
        out,
        ..
    } = node
    {
        for vid in index_inputs.iter().copied().chain([*input, *out]) {
            for &dim in &values[usize::from(vid.0)].dimensions {
                push_unique(reduced, dim);
            }
        }
    }
    if let ProblemNode::Extension {
        inputs, outputs, ..
    } = node
    {
        collect_extension_consumed_dims(inputs, outputs, values, reduced);
    }
}

fn collect_extension_consumed_dims(
    inputs: &[ValueId],
    outputs: &[ValueId],
    values: &[ValueSpec],
    reduced: &mut Vec<Dimension>,
) {
    for &in_id in inputs {
        for &dim in &values[usize::from(in_id.0)].dimensions {
            let in_any_output = outputs
                .iter()
                .any(|&out_id| values[usize::from(out_id.0)].dimensions.contains(&dim));
            if !in_any_output {
                push_unique(reduced, dim);
            }
        }
    }
}

fn collect_restricted_dims(expr: &ExprTree, restricted: &mut Vec<Dimension>) {
    for expr_node in &expr.nodes {
        if let ExprNode::Restrict { dimension, .. } = *expr_node {
            push_unique(restricted, dimension);
        }
    }
}

fn push_unique(list: &mut Vec<Dimension>, dim: Dimension) {
    if !list.contains(&dim) {
        list.push(dim);
    }
}

fn classify_dimension(
    dim: Dimension,
    reduced: &[Dimension],
    restricted: &[Dimension],
) -> DimensionRole {
    match (reduced.contains(&dim), restricted.contains(&dim)) {
        (true, _) => DimensionRole::Reduced,
        (false, true) => DimensionRole::Role,
        (false, false) => DimensionRole::Parallel,
    }
}

fn node_compute_ops<E>(node: &ProblemNode<E>, space: &Space, values: &[ValueSpec]) -> usize {
    match node {
        ProblemNode::Map { expr, out, .. } => {
            values[usize::from(out.0)].cell_count(space) * expr.nodes.len().max(1)
        }
        ProblemNode::Reduce { input, .. }
        | ProblemNode::Scan { input, .. }
        | ProblemNode::Scatter { input, .. } => values[usize::from(input.0)].cell_count(space),
        ProblemNode::Contract { dims, out, .. } => {
            let out_cells = values[usize::from(out.0)].cell_count(space);
            let k_cells: usize = dims.iter().map(|&d| space.extent(d)).product();
            2 * out_cells * k_cells
        }
        ProblemNode::Extension { outputs, .. } => outputs
            .iter()
            .map(|id| values[usize::from(id.0)].cell_count(space))
            .sum(),
    }
}

#[cfg(test)]
mod tests {
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::{Monoid, Semiring};

    use super::*;

    const M: Dimension = Dimension(0);
    const N: Dimension = Dimension(1);
    const K: Dimension = Dimension(2);
    const F32: ElemType = ElemType::Float(FloatKind::F32);

    #[test]
    fn valid_matmul_composition_passes_validation_and_computes_demand() {
        let mut pc = ProblemComposition::<()>::builder(Space::new(&[(M, 8), (N, 4), (K, 16)]));
        let lhs = pc.input(&[M, K]);
        let rhs = pc.input(&[K, N]);
        let out = pc.contract(Semiring::SumProd, &[K], lhs, rhs);
        pc.output(out);
        let comp = pc.build().expect("valid matmul");

        assert_eq!(
            comp.dimension_roles(),
            vec![
                (M, DimensionRole::Parallel),
                (N, DimensionRole::Parallel),
                (K, DimensionRole::Reduced),
            ]
        );
        let formats = ProblemFormats::uniform(2, 1, F32);
        let work = comp.demand(&formats);
        assert_eq!(work.compute_ops, 2 * 8 * 4 * 16);
        assert_eq!(work.bytes, (8 * 16 + 16 * 4 + 8 * 4) * 4);
    }

    #[test]
    fn validate_rejects_no_outputs() {
        let mut pc = ProblemComposition::<()>::builder(Space::new(&[(M, 4)]));
        let x = pc.input(&[M]);
        let _ = pc.map(&[x], |_, [x]| x);
        assert_eq!(pc.build().unwrap_err(), DomainError::NoOutputs);
    }

    #[test]
    fn validate_rejects_dimension_outside_space_and_duplicates() {
        let mut pc = ProblemComposition::<()>::builder(Space::new(&[(M, 4)]));
        let x = pc.input(&[M, N]);
        let y = pc.map_tree_on(&[x], ExprTree::identity(), &[M]);
        pc.output(y);
        assert_eq!(
            pc.build().unwrap_err(),
            DomainError::DimensionOutsideSpace(ValueId(0), N)
        );

        let mut pc2 = ProblemComposition::<()>::builder(Space::new(&[(M, 4)]));
        let x2 = pc2.input(&[M, M]);
        let y2 = pc2.map_tree_on(&[x2], ExprTree::identity(), &[M]);
        pc2.output(y2);
        assert_eq!(
            pc2.build().unwrap_err(),
            DomainError::DuplicateDimension(ValueId(0), M)
        );
    }

    #[test]
    fn validate_rejects_input_as_output_and_write_to_input() {
        let comp = ProblemComposition::<()> {
            space: Space::new(&[(M, 4)]),
            values: vec![ValueSpec::new(&[M])],
            inputs: vec![ValueId(0)],
            outputs: vec![ValueId(0)],
            nodes: vec![],
            scalar_count: 0,
        };
        assert_eq!(
            comp.validate().unwrap_err(),
            DomainError::ValueIsInputAndOutput(ValueId(0))
        );

        let comp2 = ProblemComposition::<()> {
            space: Space::new(&[(M, 4)]),
            values: vec![ValueSpec::new(&[M]), ValueSpec::new(&[M])],
            inputs: vec![ValueId(0)],
            outputs: vec![ValueId(1)],
            nodes: vec![ProblemNode::Map {
                inputs: vec![ValueId(0)],
                expr: ExprTree::identity(),
                out: ValueId(0),
            }],
            scalar_count: 0,
        };
        assert_eq!(
            comp2.validate().unwrap_err(),
            DomainError::WriteToInput(ValueId(0))
        );
    }

    #[test]
    fn validate_rejects_duplicate_producer_and_non_topological_order() {
        let dup = ProblemComposition::<()> {
            space: Space::new(&[(M, 4)]),
            values: vec![ValueSpec::new(&[M]), ValueSpec::new(&[M])],
            inputs: vec![ValueId(0)],
            outputs: vec![ValueId(1)],
            nodes: vec![
                ProblemNode::Map {
                    inputs: vec![ValueId(0)],
                    expr: ExprTree::identity(),
                    out: ValueId(1),
                },
                ProblemNode::Map {
                    inputs: vec![ValueId(0)],
                    expr: ExprTree::identity(),
                    out: ValueId(1),
                },
            ],
            scalar_count: 0,
        };
        assert_eq!(
            dup.validate().unwrap_err(),
            DomainError::DuplicateProducer(ValueId(1))
        );

        let backward = ProblemComposition::<()> {
            space: Space::new(&[(M, 4)]),
            values: vec![
                ValueSpec::new(&[M]),
                ValueSpec::new(&[M]),
                ValueSpec::new(&[M]),
            ],
            inputs: vec![ValueId(0)],
            outputs: vec![ValueId(2)],
            nodes: vec![
                ProblemNode::Map {
                    inputs: vec![ValueId(1)],
                    expr: ExprTree::identity(),
                    out: ValueId(2),
                },
                ProblemNode::Map {
                    inputs: vec![ValueId(0)],
                    expr: ExprTree::identity(),
                    out: ValueId(1),
                },
            ],
            scalar_count: 0,
        };
        assert_eq!(
            backward.validate().unwrap_err(),
            DomainError::NonTopologicalOrder(NodeId(0))
        );
    }

    #[test]
    fn validate_rejects_bad_expr_reference_and_missing_auxiliary() {
        let mut pc = ProblemComposition::<()>::builder(Space::new(&[(M, 4)]));
        let x = pc.input(&[M]);
        let y = pc.map_tree(&[x], ExprTree::add());
        pc.output(y);
        assert_eq!(
            pc.build().unwrap_err(),
            DomainError::InvalidExprReference(NodeId(0))
        );

        let mut pc2 = ProblemComposition::<()>::builder(Space::new(&[(M, 4), (N, 8)]));
        let scores = pc2.input(&[M, N]);
        let out = pc2.reduce(ReductionAlgebra::OnlineSoftmaxProduct, &[N], scores);
        pc2.output(out);
        assert_eq!(
            pc2.build().unwrap_err(),
            DomainError::MissingAuxiliaryValue(NodeId(0))
        );

        let mut pc3 = ProblemComposition::<()>::builder(Space::new(&[(M, 4), (N, 8)]));
        let v = pc3.input(&[M]);
        let out3 = pc3.reduce(Monoid::Sum, &[N], v);
        pc3.output(out3);
        assert_eq!(
            pc3.build().unwrap_err(),
            DomainError::InvalidNodeDimension(NodeId(0), N)
        );
    }
}
