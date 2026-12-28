//! Problem-rewrite pass ([`CompositionRewriter`]) simplifying a validated [`ProblemComposition`]
//! into an equivalent, cheaper composition before fusion.

use cubecl::tile::{Dimension, Space};
use cubek_std::layout::ColumnRoles;
use cubek_std::operand::{OperandBindingSpec, OperandSpec, ProjectionKind, TensorId};

use super::fuser::CompositionFuser;
use super::id_map::IdMap;
use super::id_set::IdSet;
use super::{ProblemCompositionParts, ProblemNode};

use crate::problem::{DomainTransformKind, ElementaryProblem, MapOp, ProblemComposition};

/// Rewrites a [`ProblemComposition`] by eliminating intermediate no-op casts/identities and
/// folding eligible adjacent static batch dimensions.
#[derive(Debug, Default)]
pub struct CompositionRewriter {}

impl CompositionRewriter {
    /// Creates a rewriter instance.
    pub const fn new() -> Self {
        Self {}
    }

    /// Returns a rewritten copy of `composition` using physical format details from `bindings`.
    pub fn rewrite(
        &self,
        composition: ProblemComposition,
        bindings: &[OperandBindingSpec],
    ) -> ProblemComposition {
        let without_noop = drop_noop_intermediates(composition.into_parts(), bindings);
        ProblemComposition::from_parts(fold_adjacent_batch_dims(without_noop, bindings))
    }
}

fn is_noop_map(problem: &ElementaryProblem) -> bool {
    matches!(
        problem,
        ElementaryProblem::Map(MapOp::Cast | MapOp::Identity)
    )
}

fn drop_noop_intermediates(
    mut composition: ProblemCompositionParts,
    bindings: &[OperandBindingSpec],
) -> ProblemCompositionParts {
    if !composition
        .nodes
        .iter()
        .any(|node| is_noop_map(&node.problem))
    {
        return composition;
    }
    let external_outputs: IdSet = composition.outputs.iter().map(TensorId::index).collect();
    let mut replacements: IdMap<TensorId> = IdMap::new();
    let mut kept_nodes = Vec::with_capacity(composition.nodes.len());
    for node in composition.nodes {
        if is_droppable_noop(&node, &composition.operands, bindings, &external_outputs) {
            replacements.insert(node.outputs[0].index(), node.inputs[0]);
            continue;
        }
        kept_nodes.push(node);
    }
    if replacements.is_empty() {
        composition.nodes = kept_nodes;
        return prune_unused_operands(composition);
    }
    composition.nodes = kept_nodes
        .into_iter()
        .map(|node| apply_replacements(node, &replacements))
        .collect();
    for operand in &mut composition.operands {
        let projection = core::mem::replace(&mut operand.projection, ProjectionKind::Direct);
        operand.projection =
            projection.map_auxiliary_tensor(|id| resolve_tensor(id, &replacements));
    }
    prune_unused_operands(composition)
}

fn find_operand(operands: &[OperandSpec], id: TensorId) -> Option<&OperandSpec> {
    operands
        .get(id.index())
        .filter(|spec| spec.id == id)
        .or_else(|| operands.iter().find(|spec| spec.id == id))
}

fn find_binding(bindings: &[OperandBindingSpec], id: TensorId) -> Option<&OperandBindingSpec> {
    bindings.iter().find(|binding| binding.id == id)
}

fn is_droppable_noop(
    node: &ProblemNode,
    operands: &[OperandSpec],
    bindings: &[OperandBindingSpec],
    external_outputs: &IdSet,
) -> bool {
    if !is_noop_map(&node.problem) {
        return false;
    }
    if node.inputs.len() != 1 || node.outputs.len() != 1 {
        return false;
    }
    let output_id = node.outputs[0];
    if external_outputs.contains(output_id.index()) {
        return false;
    }
    let (Some(input), Some(output)) = (
        find_operand(operands, node.inputs[0]),
        find_operand(operands, output_id),
    ) else {
        return false;
    };
    let same_format = match (
        find_binding(bindings, node.inputs[0]),
        find_binding(bindings, output_id),
    ) {
        (Some(in_binding), Some(out_binding)) => {
            in_binding.storage_elem == out_binding.storage_elem
                && in_binding.scheme == out_binding.scheme
        }
        _ => matches!(node.problem, ElementaryProblem::Map(MapOp::Identity)),
    };
    same_format
        && input.dims == output.dims
        && input.projection == ProjectionKind::Direct
        && output.projection == ProjectionKind::Direct
        && input.is_scalar == output.is_scalar
}

fn resolve_tensor(mut id: TensorId, replacements: &IdMap<TensorId>) -> TensorId {
    while let Some(&next) = replacements.get(id.index()) {
        if next == id {
            break;
        }
        id = next;
    }
    id
}

fn apply_replacements(mut node: ProblemNode, replacements: &IdMap<TensorId>) -> ProblemNode {
    if replacements.is_empty() {
        return node;
    }
    for input in &mut node.inputs {
        *input = resolve_tensor(*input, replacements);
    }
    node.problem = rewrite_problem_aux_tensors(node.problem, replacements);
    node
}

fn rewrite_problem_aux_tensors(
    problem: ElementaryProblem,
    replacements: &IdMap<TensorId>,
) -> ElementaryProblem {
    match problem {
        ElementaryProblem::Reduce {
            algebra,
            dims,
            runtime_k_input,
        } => ElementaryProblem::Reduce {
            algebra,
            dims,
            runtime_k_input: runtime_k_input.map(|id| resolve_tensor(id, replacements)),
        },
        ElementaryProblem::Scatter {
            algebra,
            index_input,
            dims,
        } => ElementaryProblem::Scatter {
            algebra,
            index_input: resolve_tensor(index_input, replacements),
            dims,
        },
        other => other,
    }
}

fn prune_unused_operands(mut composition: ProblemCompositionParts) -> ProblemCompositionParts {
    let mut used: IdSet = composition
        .inputs
        .iter()
        .chain(composition.outputs.iter())
        .map(TensorId::index)
        .collect();
    for node in &composition.nodes {
        used.extend(node.inputs.iter().map(TensorId::index));
        used.extend(node.outputs.iter().map(TensorId::index));
        if let Some(aux) = CompositionFuser::problem_auxiliary_id(&node.problem) {
            used.insert(aux.index());
        }
    }
    for operand in &composition.operands {
        if used.contains(operand.id.index())
            && let Some(aux) = operand.projection.auxiliary_tensor()
        {
            used.insert(aux.index());
        }
    }
    composition
        .operands
        .retain(|spec| used.contains(spec.id.index()));
    composition
}

/// Folds adjacent pairs of static, non-special, directly projected, unquantized batch dimensions
/// when every operand referencing either dimension lists them adjacently in the same order.
fn fold_adjacent_batch_dims(
    mut composition: ProblemCompositionParts,
    bindings: &[OperandBindingSpec],
) -> ProblemCompositionParts {
    let static_count = composition
        .space
        .dimensions()
        .filter(|dim| {
            !composition.space.is_dynamic(*dim) && !composition.dynamic_dims.contains(dim)
        })
        .count();
    if static_count < 2 {
        return composition;
    }
    let protected = collect_protected_dims(&composition, bindings);
    if !has_foldable_pair(&composition, &protected) {
        return composition;
    }
    let mut dims: Vec<(Dimension, usize, bool)> = read_space_dims(&composition.space);
    let mut index = 0usize;
    while index + 1 < dims.len() {
        let (outer, outer_extent, outer_dyn) = dims[index];
        let (inner, inner_extent, inner_dyn) = dims[index + 1];
        if outer_dyn
            || inner_dyn
            || protected.contains(usize::from(outer.0))
            || protected.contains(usize::from(inner.0))
            || !can_fold_pair(outer, inner, &composition.operands)
        {
            index += 1;
            continue;
        }
        dims[index].1 = outer_extent.saturating_mul(inner_extent);
        dims.remove(index + 1);
        remove_folded_dim(inner, &mut composition.operands, &mut composition.nodes);
    }
    composition.space = rebuild_space(&dims);
    composition
}

fn has_foldable_pair(composition: &ProblemCompositionParts, protected: &IdSet) -> bool {
    (0..composition.space.rank().saturating_sub(1)).any(|index| {
        let outer = composition.space.dimension_at(index);
        let inner = composition.space.dimension_at(index + 1);
        !composition.space.is_dynamic(outer)
            && !composition.space.is_dynamic(inner)
            && !protected.contains(usize::from(outer.0))
            && !protected.contains(usize::from(inner.0))
            && can_fold_pair(outer, inner, &composition.operands)
    })
}

fn read_space_dims(space: &Space) -> Vec<(Dimension, usize, bool)> {
    space
        .dimensions()
        .map(|dim| {
            let dynamic = space.is_dynamic(dim);
            let extent = match dynamic {
                true => 1,
                false => space.extent(dim),
            };
            (dim, extent, dynamic)
        })
        .collect()
}

fn rebuild_space(dims: &[(Dimension, usize, bool)]) -> Space {
    let extents: Vec<(Dimension, usize)> = dims.iter().map(|&(d, e, _)| (d, e)).collect();
    let dynamic: Vec<Dimension> = dims
        .iter()
        .filter(|&&(_, _, d)| d)
        .map(|&(d, _, _)| d)
        .collect();
    Space::new(&extents).with_dynamic(&dynamic)
}

fn collect_protected_dims(
    composition: &ProblemCompositionParts,
    bindings: &[OperandBindingSpec],
) -> IdSet {
    let mut protected: IdSet = composition
        .dynamic_dims
        .iter()
        .map(|dim| usize::from(dim.0))
        .collect();
    let mul_outputs: IdSet = composition
        .nodes
        .iter()
        .filter(|node| node.problem == ElementaryProblem::Map(MapOp::Mul))
        .flat_map(|node| node.outputs.iter().map(TensorId::index))
        .collect();
    for node in &composition.nodes {
        collect_node_special_dims(
            &node.problem,
            &node.inputs,
            &node.subspace_dims,
            &mul_outputs,
            &mut protected,
        );
    }
    for operand in &composition.operands {
        let binding = find_binding(bindings, operand.id);
        let is_quantized = binding.is_some_and(|b| b.scheme.levels().count() > 0);
        if operand.projection != ProjectionKind::Direct
            || operand.roles != ColumnRoles::Single
            || is_quantized
        {
            protected.extend(operand.dims.iter().map(|dim| usize::from(dim.0)));
        }
        if let Some(aux_id) = operand.projection.auxiliary_tensor()
            && let Some(aux) = composition.operands.iter().find(|op| op.id == aux_id)
        {
            protected.extend(aux.dims.iter().map(|dim| usize::from(dim.0)));
        }
        if let Some(binding) = binding {
            if let Some(inner_dim) = binding.inner_dim {
                protected.insert(usize::from(inner_dim.0));
            }
            protected.extend(binding.static_dims.iter().map(|dim| usize::from(dim.0)));
        }
    }
    protected
}

fn collect_node_special_dims(
    problem: &ElementaryProblem,
    inputs: &[TensorId],
    subspace_dims: &[Dimension],
    mul_outputs: &IdSet,
    protected: &mut IdSet,
) {
    match problem {
        ElementaryProblem::Map(MapOp::Restrict { dim, .. } | MapOp::DivExtent { dim }) => {
            protected.insert(usize::from(dim.0));
        }
        ElementaryProblem::Map(
            MapOp::BandMask { .. } | MapOp::ComposePageIndex { .. } | MapOp::Cast,
        ) => {
            protected.extend(subspace_dims.iter().map(|dim| usize::from(dim.0)));
        }
        ElementaryProblem::Map(_) => {}
        ElementaryProblem::Contract { .. } => {
            protected.extend(subspace_dims.iter().map(|dim| usize::from(dim.0)));
        }
        ElementaryProblem::Reduce {
            algebra: cubek_std::algebra::Algebra::OnlineSoftmax,
            ..
        } => {
            protected.extend(subspace_dims.iter().map(|dim| usize::from(dim.0)));
        }
        ElementaryProblem::Reduce {
            algebra: cubek_std::algebra::Algebra::Monoid(cubecl::tile::Monoid::Sum),
            dims,
            ..
        } if inputs.len() == 1
            && mul_outputs.contains(inputs[0].index())
            && subspace_dims.len() >= dims.len() + 2 =>
        {
            protected.extend(subspace_dims.iter().map(|dim| usize::from(dim.0)));
        }
        ElementaryProblem::Reduce { dims, .. } | ElementaryProblem::Scatter { dims, .. } => {
            protected.extend(dims.iter().map(|dim| usize::from(dim.0)));
        }
        ElementaryProblem::Scan { dim, .. } => {
            protected.insert(usize::from(dim.0));
        }
        ElementaryProblem::DomainTransform(DomainTransformKind::Fft { dim, .. }) => {
            protected.insert(usize::from(dim.0));
        }
    }
}

fn can_fold_pair(outer: Dimension, inner: Dimension, operands: &[OperandSpec]) -> bool {
    operands
        .iter()
        .try_fold(false, |used, operand| {
            let has_outer = operand.dims.iter().position(|&d| d == outer);
            let has_inner = operand.dims.iter().position(|&d| d == inner);
            match (has_outer, has_inner) {
                (None, None) => Some(used),
                (Some(o), Some(i)) if o + 1 == i => Some(true),
                _ => None,
            }
        })
        .unwrap_or(false)
}

fn remove_folded_dim(inner: Dimension, operands: &mut [OperandSpec], nodes: &mut [ProblemNode]) {
    for operand in operands {
        operand.dims.retain(|&d| d != inner);
    }
    for node in nodes {
        node.subspace_dims.retain(|&d| d != inner);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::Monoid;
    use cubek_std::algebra::Algebra;
    use cubek_std::layout::ColumnRoles;
    use cubek_std::operand::NodeId;

    const B0: Dimension = Dimension(0);
    const B1: Dimension = Dimension(1);
    const K: Dimension = Dimension(2);

    fn f32_operand(id: u16, dims: &[Dimension]) -> OperandSpec {
        OperandSpec {
            id: TensorId::new(id),
            dims: dims.to_vec(),
            projection: ProjectionKind::Direct,
            roles: ColumnRoles::Single,
            is_scalar: false,
        }
    }

    #[test]
    fn drops_intermediate_noop_cast() {
        let comp = ProblemComposition::from_parts(ProblemCompositionParts {
            space: Space::new(&[(B0, 4)]),
            operands: vec![
                f32_operand(0, &[B0]),
                f32_operand(1, &[B0]),
                f32_operand(2, &[B0]),
            ],
            nodes: vec![
                ProblemNode {
                    id: NodeId::new(0),
                    problem: ElementaryProblem::Map(MapOp::Cast),
                    inputs: vec![TensorId::new(0)],
                    outputs: vec![TensorId::new(1)],
                    subspace_dims: vec![B0],
                },
                ProblemNode {
                    id: NodeId::new(1),
                    problem: ElementaryProblem::Map(MapOp::Silu),
                    inputs: vec![TensorId::new(1)],
                    outputs: vec![TensorId::new(2)],
                    subspace_dims: vec![B0],
                },
            ],
            inputs: vec![TensorId::new(0)],
            outputs: vec![TensorId::new(2)],
            dynamic_dims: vec![],
        });
        let f32_elem = ElemType::Float(FloatKind::F32);
        let bindings = [
            OperandBindingSpec::plain(TensorId::new(0), f32_elem),
            OperandBindingSpec::plain(TensorId::new(1), f32_elem),
        ];
        let rewritten = CompositionRewriter::new().rewrite(comp, &bindings);
        assert_eq!(rewritten.nodes().len(), 1);
        assert_eq!(rewritten.nodes()[0].inputs, vec![TensorId::new(0)]);
        assert_eq!(rewritten.operands().len(), 2);
    }

    #[test]
    fn folds_adjacent_static_batch_dims_but_keeps_reduced_dim() {
        let comp = ProblemComposition::from_parts(ProblemCompositionParts {
            space: Space::new(&[(B0, 2), (B1, 3), (K, 8)]),
            operands: vec![f32_operand(0, &[B0, B1, K]), f32_operand(1, &[B0, B1])],
            nodes: vec![ProblemNode {
                id: NodeId::new(0),
                problem: ElementaryProblem::Reduce {
                    algebra: Algebra::Monoid(Monoid::Sum),
                    dims: vec![K],
                    runtime_k_input: None,
                },
                inputs: vec![TensorId::new(0)],
                outputs: vec![TensorId::new(1)],
                subspace_dims: vec![B0, B1, K],
            }],
            inputs: vec![TensorId::new(0)],
            outputs: vec![TensorId::new(1)],
            dynamic_dims: vec![],
        });
        let f32_elem = ElemType::Float(FloatKind::F32);
        let bindings = [
            OperandBindingSpec::plain(TensorId::new(0), f32_elem),
            OperandBindingSpec::plain(TensorId::new(1), f32_elem),
        ];
        let rewritten = CompositionRewriter::new().rewrite(comp, &bindings);
        assert_eq!(rewritten.space().rank(), 2);
        assert_eq!(rewritten.space().extent(B0), 6);
        assert_eq!(rewritten.space().extent(K), 8);
        assert_eq!(rewritten.operands()[0].dims, vec![B0, K]);
        assert_eq!(rewritten.operands()[1].dims, vec![B0]);
    }

    #[test]
    fn drops_noop_listed_after_consumer() {
        let comp = ProblemComposition::from_parts(ProblemCompositionParts {
            space: Space::new(&[(K, 4)]),
            operands: vec![
                f32_operand(0, &[K]),
                f32_operand(1, &[K]),
                f32_operand(2, &[K]),
            ],
            nodes: vec![
                ProblemNode {
                    id: NodeId::new(1),
                    problem: ElementaryProblem::Map(MapOp::Silu),
                    inputs: vec![TensorId::new(1)],
                    outputs: vec![TensorId::new(2)],
                    subspace_dims: vec![K],
                },
                ProblemNode {
                    id: NodeId::new(0),
                    problem: ElementaryProblem::Map(MapOp::Identity),
                    inputs: vec![TensorId::new(0)],
                    outputs: vec![TensorId::new(1)],
                    subspace_dims: vec![K],
                },
            ],
            inputs: vec![TensorId::new(0)],
            outputs: vec![TensorId::new(2)],
            dynamic_dims: vec![],
        });
        let f32_elem = ElemType::Float(FloatKind::F32);
        let bindings = [
            OperandBindingSpec::plain(TensorId::new(0), f32_elem),
            OperandBindingSpec::plain(TensorId::new(1), f32_elem),
        ];
        let rewritten = CompositionRewriter::new().rewrite(comp, &bindings);
        assert_eq!(rewritten.nodes().len(), 1);
        assert_eq!(rewritten.nodes()[0].inputs, vec![TensorId::new(0)]);
        assert_eq!(rewritten.operands().len(), 2);
    }

    #[test]
    fn protects_restrict_and_div_extent_dims_from_batch_folding() {
        let mut comp = ProblemComposition::new(Space::new(&[(B0, 2), (B1, 3), (K, 8)]));
        let x = comp.input(&[B0, B1, K]);
        let restricted = comp.restrict(x, B1, 0);
        let scaled = comp.map(MapOp::DivExtent { dim: K }, &[restricted]);
        comp.output(scaled);
        let f32_elem = ElemType::Float(FloatKind::F32);
        let bindings = [
            OperandBindingSpec::plain(x, f32_elem),
            OperandBindingSpec::plain(scaled, f32_elem),
        ];
        let rewritten = CompositionRewriter::new().rewrite(comp, &bindings);
        assert!(rewritten.space().contains(B0));
        assert!(rewritten.space().contains(B1));
        assert!(rewritten.space().contains(K));
        assert_eq!(rewritten.space().extent(B1), 3);
        assert_eq!(rewritten.space().extent(K), 8);
    }

    #[test]
    fn protects_div_extent_dim_in_both_adjacent_orders() {
        let f32_elem = ElemType::Float(FloatKind::F32);
        for dims in [[(K, 8), (B0, 2)], [(B0, 2), (K, 8)]] {
            let dim_ids = [dims[0].0, dims[1].0];
            let mut comp = ProblemComposition::new(Space::new(&dims));
            let x = comp.input(&dim_ids);
            let scaled = comp.map(MapOp::DivExtent { dim: K }, &[x]);
            comp.output(scaled);
            let bindings = [
                OperandBindingSpec::plain(x, f32_elem),
                OperandBindingSpec::plain(scaled, f32_elem),
            ];
            let rewritten = CompositionRewriter::new().rewrite(comp, &bindings);
            assert_eq!(rewritten.space().rank(), 2);
            assert!(rewritten.space().contains(K));
            assert!(rewritten.space().contains(B0));
            assert_eq!(rewritten.space().extent(K), 8);
            assert_eq!(rewritten.space().extent(B0), 2);
        }
    }

    #[test]
    fn protects_auxiliary_projection_table_dims_from_batch_folding() {
        use cubek_std::matmul_dimensions::{EXPERT, M, N};
        use cubek_std::operand::ProjectionKind;

        let f32_elem = ElemType::Float(FloatKind::F32);
        let u32_elem = ElemType::UInt(cubecl::ir::UIntKind::U32);
        let mut comp = ProblemComposition::new(Space::new(&[
            (B0, 2),
            (B1, 3),
            (M, 4),
            (N, 8),
            (K, 16),
            (EXPERT, 4),
        ]));
        let lhs = comp.input(&[B0, B1, M, K]);
        let routes = comp.input(&[B0, B1]);
        let rhs = comp.input(&[EXPERT, K, N]);
        comp.set_projection(
            rhs,
            ProjectionKind::Slabbed {
                table_input: routes,
                slab_dim: EXPERT,
            },
        );
        let out = comp.contract(lhs, rhs, cubecl::tile::Semiring::SumProd, &[K]);
        comp.output(out);
        let bindings = [
            OperandBindingSpec::plain(lhs, f32_elem),
            OperandBindingSpec::plain(routes, u32_elem),
            OperandBindingSpec::plain(rhs, f32_elem),
            OperandBindingSpec::plain(out, f32_elem),
        ];
        let rewritten = CompositionRewriter::new().rewrite(comp, &bindings);
        assert!(rewritten.space().contains(B0));
        assert!(rewritten.space().contains(B1));
        assert_eq!(rewritten.space().extent(B0), 2);
        assert_eq!(rewritten.space().extent(B1), 3);
    }
}
