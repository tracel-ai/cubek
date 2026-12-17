//! Problem-rewrite pass ([`CompositionRewriter`]) simplifying a validated [`ProblemComposition`]
//! into an equivalent, cheaper composition before fusion.

use std::collections::{HashMap, HashSet};

use cubecl::tile::{Dimension, Space};
use cubek_std::operand::{OperandSpec, ProjectionKind, TensorId};

use crate::problem::{
    DomainTransformKind, ElementaryProblem, MapOp, ProblemComposition, ProblemNode,
};

/// Rewrites a [`ProblemComposition`] by eliminating intermediate no-op casts/identities and
/// folding eligible adjacent static batch dimensions.
#[derive(Debug, Default)]
pub struct CompositionRewriter {}

impl CompositionRewriter {
    /// Creates a rewriter instance.
    pub const fn new() -> Self {
        Self {}
    }

    /// Returns a rewritten copy of `composition`.
    pub fn rewrite(&self, composition: ProblemComposition) -> ProblemComposition {
        let without_noop = drop_noop_intermediates(composition);
        fold_adjacent_batch_dims(without_noop)
    }
}

fn drop_noop_intermediates(mut composition: ProblemComposition) -> ProblemComposition {
    let external_outputs: HashSet<TensorId> = composition.outputs.iter().copied().collect();
    let operand_map: HashMap<TensorId, &OperandSpec> = composition
        .operands
        .iter()
        .map(|spec| (spec.id, spec))
        .collect();
    let mut replacements: HashMap<TensorId, TensorId> = HashMap::new();
    let mut kept_nodes = Vec::with_capacity(composition.nodes.len());
    for node in composition.nodes {
        let rewritten = apply_replacements(node, &replacements);
        if is_droppable_noop(&rewritten, &operand_map, &external_outputs) {
            replacements.insert(rewritten.outputs[0], rewritten.inputs[0]);
            continue;
        }
        kept_nodes.push(rewritten);
    }
    composition.nodes = kept_nodes;
    prune_unused_operands(composition)
}

fn is_droppable_noop(
    node: &ProblemNode,
    operands: &HashMap<TensorId, &OperandSpec>,
    external_outputs: &HashSet<TensorId>,
) -> bool {
    if !matches!(
        node.problem,
        ElementaryProblem::Map(MapOp::Cast | MapOp::Identity)
    ) {
        return false;
    }
    if node.inputs.len() != 1 || node.outputs.len() != 1 {
        return false;
    }
    let output_id = node.outputs[0];
    if external_outputs.contains(&output_id) {
        return false;
    }
    let (Some(input), Some(output)) = (operands.get(&node.inputs[0]), operands.get(&output_id))
    else {
        return false;
    };
    input.storage_elem == output.storage_elem
        && input.scheme == output.scheme
        && input.dims == output.dims
        && input.projection == ProjectionKind::Direct
        && output.projection == ProjectionKind::Direct
        && input.is_scalar == output.is_scalar
}

fn resolve_tensor(mut id: TensorId, replacements: &HashMap<TensorId, TensorId>) -> TensorId {
    while let Some(&next) = replacements.get(&id) {
        if next == id {
            break;
        }
        id = next;
    }
    id
}

fn apply_replacements(
    mut node: ProblemNode,
    replacements: &HashMap<TensorId, TensorId>,
) -> ProblemNode {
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
    replacements: &HashMap<TensorId, TensorId>,
) -> ElementaryProblem {
    match problem {
        ElementaryProblem::Map(MapOp::RsqrtEps { eps_input }) => {
            ElementaryProblem::Map(MapOp::RsqrtEps {
                eps_input: resolve_tensor(eps_input, replacements),
            })
        }
        ElementaryProblem::Map(MapOp::Rotary { device_pos_input }) => {
            ElementaryProblem::Map(MapOp::Rotary {
                device_pos_input: device_pos_input.map(|id| resolve_tensor(id, replacements)),
            })
        }
        ElementaryProblem::Map(MapOp::AttentionMask {
            causal,
            window_input,
            alibi,
        }) => ElementaryProblem::Map(MapOp::AttentionMask {
            causal,
            window_input: window_input.map(|id| resolve_tensor(id, replacements)),
            alibi,
        }),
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

fn prune_unused_operands(mut composition: ProblemComposition) -> ProblemComposition {
    let mut used: HashSet<TensorId> = composition
        .inputs
        .iter()
        .chain(composition.outputs.iter())
        .copied()
        .collect();
    for node in &composition.nodes {
        used.extend(node.inputs.iter().copied());
        used.extend(node.outputs.iter().copied());
        collect_aux_tensors(&node.problem, &mut used);
    }
    for operand in &composition.operands {
        if used.contains(&operand.id) {
            collect_projection_tensor(&operand.projection, &mut used);
        }
    }
    composition.operands.retain(|spec| used.contains(&spec.id));
    composition
}

fn collect_aux_tensors(problem: &ElementaryProblem, used: &mut HashSet<TensorId>) {
    match problem {
        ElementaryProblem::Map(MapOp::RsqrtEps { eps_input }) => {
            used.insert(*eps_input);
        }
        ElementaryProblem::Map(MapOp::Rotary {
            device_pos_input: Some(id),
        })
        | ElementaryProblem::Map(MapOp::AttentionMask {
            window_input: Some(id),
            ..
        })
        | ElementaryProblem::Reduce {
            runtime_k_input: Some(id),
            ..
        }
        | ElementaryProblem::Scatter {
            index_input: id, ..
        } => {
            used.insert(*id);
        }
        _ => {}
    }
}

fn collect_projection_tensor(projection: &ProjectionKind, used: &mut HashSet<TensorId>) {
    match projection {
        ProjectionKind::Shifted { offset_input } => {
            used.insert(*offset_input);
        }
        ProjectionKind::Indexed { table_input } | ProjectionKind::Slabbed { table_input, .. } => {
            used.insert(*table_input);
        }
        ProjectionKind::Paged {
            page_table_input, ..
        } => {
            used.insert(*page_table_input);
        }
        ProjectionKind::Direct
        | ProjectionKind::Windowed { .. }
        | ProjectionKind::Resampled { .. } => {}
    }
}

/// Folds adjacent pairs of static, non-special, directly projected, unquantized batch dimensions
/// when every operand referencing either dimension lists them adjacently in the same order.
fn fold_adjacent_batch_dims(mut composition: ProblemComposition) -> ProblemComposition {
    let protected = collect_protected_dims(&composition);
    let mut dims: Vec<(Dimension, usize, bool)> = read_space_dims(&composition.space);
    let mut index = 0usize;
    while index + 1 < dims.len() {
        let (outer, outer_extent, outer_dyn) = dims[index];
        let (inner, inner_extent, inner_dyn) = dims[index + 1];
        if outer_dyn
            || inner_dyn
            || protected.contains(&outer)
            || protected.contains(&inner)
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

fn collect_protected_dims(composition: &ProblemComposition) -> HashSet<Dimension> {
    let mut protected: HashSet<Dimension> = composition.dynamic_dims.iter().copied().collect();
    for node in &composition.nodes {
        collect_node_special_dims(&node.problem, &mut protected);
    }
    for operand in &composition.operands {
        if operand.projection != ProjectionKind::Direct || operand.scheme.levels().count() > 0 {
            protected.extend(operand.dims.iter().copied());
        }
    }
    protected
}

fn collect_node_special_dims(problem: &ElementaryProblem, protected: &mut HashSet<Dimension>) {
    match problem {
        ElementaryProblem::Map(MapOp::GatedSilu { role_dim }) => {
            protected.insert(*role_dim);
        }
        ElementaryProblem::Map(_) => {}
        ElementaryProblem::Reduce { dims, .. }
        | ElementaryProblem::Contract { dims, .. }
        | ElementaryProblem::Scatter { dims, .. } => {
            protected.extend(dims.iter().copied());
        }
        ElementaryProblem::Scan { dim, .. } => {
            protected.insert(*dim);
        }
        ElementaryProblem::DomainTransform(DomainTransformKind::Fft { dim, .. }) => {
            protected.insert(*dim);
        }
    }
}

fn can_fold_pair(outer: Dimension, inner: Dimension, operands: &[OperandSpec]) -> bool {
    let mut used = false;
    for operand in operands {
        let has_outer = operand.dims.iter().position(|&d| d == outer);
        let has_inner = operand.dims.iter().position(|&d| d == inner);
        match (has_outer, has_inner) {
            (None, None) => {}
            (Some(o), Some(i)) if o + 1 == i => used = true,
            _ => return false,
        }
    }
    used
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
    use cubecl::quant::scheme::{QuantScheme, QuantStore, QuantValue};
    use cubek_std::algebra::Algebra;
    use cubek_std::layout::ColumnRoles;
    use cubek_std::operand::NodeId;

    const B0: Dimension = Dimension(0);
    const B1: Dimension = Dimension(1);
    const K: Dimension = Dimension(2);

    fn f32_operand(id: u16, dims: &[Dimension]) -> OperandSpec {
        OperandSpec {
            id: TensorId::new(id),
            scheme: QuantScheme::new(QuantValue::F32, QuantStore::Native),
            storage_elem: ElemType::Float(FloatKind::F32),
            dims: dims.to_vec(),
            codebook: None,
            projection: ProjectionKind::Direct,
            roles: ColumnRoles::Single,
            is_scalar: false,
        }
    }

    #[test]
    fn drops_intermediate_noop_cast() {
        let comp = ProblemComposition {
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
        };
        let rewritten = CompositionRewriter::new().rewrite(comp);
        assert_eq!(rewritten.nodes.len(), 1);
        assert_eq!(rewritten.nodes[0].inputs, vec![TensorId::new(0)]);
        assert_eq!(rewritten.operands.len(), 2);
    }

    #[test]
    fn folds_adjacent_static_batch_dims_but_keeps_reduced_dim() {
        let comp = ProblemComposition {
            space: Space::new(&[(B0, 2), (B1, 3), (K, 8)]),
            operands: vec![f32_operand(0, &[B0, B1, K]), f32_operand(1, &[B0, B1])],
            nodes: vec![ProblemNode {
                id: NodeId::new(0),
                problem: ElementaryProblem::Reduce {
                    algebra: Algebra::Add,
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
        };
        let rewritten = CompositionRewriter::new().rewrite(comp);
        assert_eq!(rewritten.space.rank(), 2);
        assert_eq!(rewritten.space.extent(B0), 6);
        assert_eq!(rewritten.space.extent(K), 8);
        assert_eq!(rewritten.operands[0].dims, vec![B0, K]);
        assert_eq!(rewritten.operands[1].dims, vec![B0]);
    }
}
