//! Problem-rewrite pass ([`CompositionRewriter`]) simplifying a validated [`ProblemComposition`]
//! into an equivalent, cheaper composition before fusion.

use cubecl::tile::{Dimension, Monoid, Space};
use cubek_std::algebra::Algebra;
use cubek_std::layout::ColumnRoles;
use cubek_std::operand::{OperandBindingSpec, OperandSpec, ProjectionKind, TensorId};

use super::id_map::IdMap;
use super::id_set::IdSet;
use super::{ProblemCompositionParts, ProblemNode};

use crate::problem::{MapOp, ProblemComposition};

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

fn extend_dims(set: &mut IdSet, dims: &[Dimension]) {
    set.extend(dims.iter().map(|dim| usize::from(dim.0)));
}

fn drop_noop_intermediates(
    mut composition: ProblemCompositionParts,
    bindings: &[OperandBindingSpec],
) -> ProblemCompositionParts {
    if !composition
        .nodes
        .iter()
        .any(|node| node.problem.as_map().is_some_and(MapOp::is_noop))
    {
        return composition;
    }
    let external_outputs: IdSet = composition.outputs.iter().map(TensorId::index).collect();
    let mut replacements: IdMap<TensorId> = IdMap::new();
    let mut kept_nodes = Vec::with_capacity(composition.nodes.len());
    for node in composition.nodes {
        if let Some((input_id, output_id)) =
            droppable_noop_io(&node, &composition.operands, bindings, &external_outputs)
        {
            replacements.insert(output_id.index(), input_id);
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

fn has_compatible_noop_format(
    op: MapOp,
    bindings: &[OperandBindingSpec],
    input_id: TensorId,
    output_id: TensorId,
) -> bool {
    match (
        find_binding(bindings, input_id),
        find_binding(bindings, output_id),
    ) {
        (Some(in_binding), Some(out_binding)) => {
            in_binding.storage_elem == out_binding.storage_elem
                && in_binding.scheme == out_binding.scheme
        }
        _ => op == MapOp::Identity,
    }
}

fn droppable_noop_io(
    node: &ProblemNode,
    operands: &[OperandSpec],
    bindings: &[OperandBindingSpec],
    external_outputs: &IdSet,
) -> Option<(TensorId, TensorId)> {
    let op = node.problem.as_map().filter(|op| op.is_noop())?;
    let (input_id, output_id) = node.unary_io()?;
    if external_outputs.contains(output_id.index()) {
        return None;
    }
    let input = find_operand(operands, input_id)?;
    let output = find_operand(operands, output_id)?;
    let same_layout = input.dims == output.dims
        && input.projection == ProjectionKind::Direct
        && output.projection == ProjectionKind::Direct
        && input.is_scalar == output.is_scalar;
    (same_layout && has_compatible_noop_format(op, bindings, input_id, output_id))
        .then_some((input_id, output_id))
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
    node.problem = node
        .problem
        .map_auxiliary_tensor(|id| resolve_tensor(id, replacements));
    node
}

fn prune_unused_operands(mut composition: ProblemCompositionParts) -> ProblemCompositionParts {
    let mut used: IdSet = composition
        .inputs
        .iter()
        .chain(composition.outputs.iter())
        .map(TensorId::index)
        .collect();
    for node in &composition.nodes {
        used.extend(
            node.inputs
                .iter()
                .chain(&node.outputs)
                .copied()
                .chain(node.problem.auxiliary_tensor())
                .map(|id| id.index()),
        );
    }
    for operand in &composition.operands {
        if let Some(aux) = operand
            .projection
            .auxiliary_tensor()
            .filter(|_| used.contains(operand.id.index()))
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
    let mut dims = read_space_dims(&composition.space);
    let mut index = 0usize;
    while index + 1 < dims.len() {
        let (outer, outer_extent, outer_dyn) = dims[index];
        let (inner, inner_extent, inner_dyn) = dims[index + 1];
        if outer_dyn
            || inner_dyn
            || !is_foldable_pair(outer, inner, &protected, &composition.operands)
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

fn is_foldable_pair(
    outer: Dimension,
    inner: Dimension,
    protected: &IdSet,
    operands: &[OperandSpec],
) -> bool {
    !protected.contains(usize::from(outer.0))
        && !protected.contains(usize::from(inner.0))
        && can_fold_pair(outer, inner, operands)
}

fn has_foldable_pair(composition: &ProblemCompositionParts, protected: &IdSet) -> bool {
    (0..composition.space.rank().saturating_sub(1)).any(|index| {
        let outer = composition.space.dimension_at(index);
        let inner = composition.space.dimension_at(index + 1);
        !composition.space.is_dynamic(outer)
            && !composition.space.is_dynamic(inner)
            && is_foldable_pair(outer, inner, protected, &composition.operands)
    })
}

fn read_space_dims(space: &Space) -> Vec<(Dimension, usize, bool)> {
    space
        .dimensions()
        .map(|dim| {
            let dynamic = space.is_dynamic(dim);
            let extent = if dynamic { 1 } else { space.extent(dim) };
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
    let mut protected = IdSet::new();
    extend_dims(&mut protected, &composition.dynamic_dims);
    let mul_outputs: IdSet = composition
        .nodes
        .iter()
        .filter(|node| node.problem.as_map().is_some_and(|op| op == MapOp::Mul))
        .flat_map(|node| node.outputs.iter().map(TensorId::index))
        .collect();
    for node in &composition.nodes {
        collect_node_special_dims(node, &mul_outputs, &mut protected);
    }
    for operand in &composition.operands {
        collect_operand_protected_dims(operand, &composition.operands, bindings, &mut protected);
    }
    protected
}

fn collect_operand_protected_dims(
    operand: &OperandSpec,
    operands: &[OperandSpec],
    bindings: &[OperandBindingSpec],
    protected: &mut IdSet,
) {
    let binding = find_binding(bindings, operand.id);
    let protect_self = operand.projection != ProjectionKind::Direct
        || operand.roles != ColumnRoles::Single
        || binding.is_some_and(|b| b.scheme.levels().next().is_some());
    if protect_self {
        extend_dims(protected, &operand.dims);
    }
    let aux_dims = operand
        .projection
        .auxiliary_tensor()
        .and_then(|id| find_operand(operands, id))
        .map_or(&[][..], |aux| aux.dims.as_slice());
    extend_dims(protected, aux_dims);
    let Some(binding) = binding else {
        return;
    };
    extend_dims(protected, binding.inner_dim.as_slice());
    extend_dims(protected, binding.static_dims.as_slice());
}

fn protects_whole_subspace(node: &ProblemNode, mul_outputs: &IdSet) -> bool {
    if node.problem.as_contract().is_some() {
        return true;
    }
    if let Some(op) = node.problem.as_map() {
        return matches!(
            op,
            MapOp::BandMask { .. } | MapOp::ComposePageIndex { .. } | MapOp::Cast
        );
    }
    let Some(reduce) = node.problem.as_reduce() else {
        return false;
    };
    reduce.algebra == Algebra::OnlineSoftmax
        || (reduce.algebra == Algebra::Monoid(Monoid::Sum)
            && node.inputs.len() == 1
            && mul_outputs.contains(node.inputs[0].index())
            && node.subspace_dims.len() >= reduce.dims.len() + 2)
}

fn collect_node_special_dims(node: &ProblemNode, mul_outputs: &IdSet, protected: &mut IdSet) {
    let dims = if protects_whole_subspace(node, mul_outputs) {
        node.subspace_dims.as_slice()
    } else {
        node.problem.referenced_dims()
    };
    extend_dims(protected, dims);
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
    use crate::problem::ElementaryProblem;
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
