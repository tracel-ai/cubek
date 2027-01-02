//! Structural fusion pass ([`CompositionFuser`]) partitioning a validated [`ProblemComposition`]
//! into one or more [`StagePlan`]s strictly from DAG structure.

use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::{Dimension, Monoid, Space};
use cubek_std::algebra::Algebra;
use cubek_std::operand::{NodeId, OperandBindingSpec, OperandSpec, ProjectionKind, TensorId};
use cubek_std::routine::ScratchSpec;

use crate::problem::{ElementaryProblem, MapOp, ProblemComposition};

use super::id_map::IdMap;
use super::id_set::IdSet;
use super::topological::TopologicalOrderer;
use super::{ProblemNode, ReduceProblemRef, StagePlan, StageProblem};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StageShape {
    Pointwise,
    Reduction,
    DualReduction,
    ClosedReduction,
    Contraction,
    BridgedContraction,
    DualContraction,
    ClosedContraction,
    Standalone,
}

/// Groups nodes of a [`ProblemComposition`] into fusible single-launch [`StagePlan`]s using only
/// structural graph patterns.
#[derive(Debug, Default)]
pub struct CompositionFuser {}

impl CompositionFuser {
    /// Creates a fuser instance.
    pub const fn new() -> Self {
        Self {}
    }

    /// Partitions `composition` into one or more [`StagePlan`]s in deterministic execution order.
    pub fn fuse(
        &self,
        composition: ProblemComposition,
        bindings: &[OperandBindingSpec],
    ) -> Vec<StagePlan> {
        let parts = composition.into_parts();
        if parts.nodes.len() == 1 {
            let external_set = id_set_from_tensors(&parts.outputs);
            return vec![build_single_stage(
                parts.space,
                parts.nodes,
                &external_set,
                parts.operands,
                bindings,
                parts.dynamic_dims,
            )];
        }
        let ordered = topological_nodes(parts.nodes);
        let groups = group_by_structure(ordered, &parts.operands);
        build_stage_plans(
            parts.space,
            parts.operands,
            &parts.outputs,
            groups,
            bindings,
            parts.dynamic_dims,
        )
    }
}

fn id_set_from_tensors(ids: &[TensorId]) -> IdSet {
    ids.iter().map(TensorId::index).collect()
}

fn produced_ids(nodes: &[ProblemNode]) -> IdSet {
    nodes
        .iter()
        .flat_map(|node| node.outputs.iter().map(TensorId::index))
        .collect()
}

fn find_spec<T>(specs: &[T], id: TensorId, key: impl Fn(&T) -> TensorId) -> Option<&T> {
    specs
        .get(id.index())
        .filter(|spec| key(spec) == id)
        .or_else(|| specs.iter().rfind(|spec| key(spec) == id))
}

fn topological_nodes(nodes: Vec<ProblemNode>) -> Vec<ProblemNode> {
    let mut producers: IdMap<NodeId> = IdMap::new();
    for node in &nodes {
        for &output in &node.outputs {
            producers.insert(output.index(), node.id);
        }
    }
    TopologicalOrderer::new().order_nodes(nodes, &producers)
}

fn classify_node(problem: &ElementaryProblem) -> StageShape {
    if problem.as_map().is_some() {
        return StageShape::Pointwise;
    }
    if problem.is_non_selection_reduce() {
        return StageShape::Reduction;
    }
    if problem.as_contract().is_some() {
        return StageShape::Contraction;
    }
    StageShape::Standalone
}

fn sole_static_reduce(node: &ProblemNode) -> Option<(ReduceProblemRef<'_>, TensorId)> {
    let reduce = node.problem.as_reduce()?;
    let output = node.sole_output()?;
    reduce.runtime_k_input.is_none().then_some((reduce, output))
}

fn is_full_space_max_abs(node: &ProblemNode, operands: &[OperandSpec]) -> bool {
    sole_static_reduce(node).is_some_and(|(reduce, output)| {
        reduce.algebra == Algebra::MaxAbs
            && !reduce.dims.is_empty()
            && find_spec(operands, output, |spec| spec.id).is_some_and(|spec| spec.dims.is_empty())
    })
}

fn is_grad_row_sum(node: &ProblemNode, nodes: &[ProblemNode]) -> bool {
    sole_static_reduce(node).is_some_and(|(reduce, sum_out)| {
        reduce.algebra == Algebra::Monoid(Monoid::Sum)
            && reduce.dims.len() == 1
            && nodes.iter().any(|other| {
                other.problem.as_map() == Some(MapOp::Sub) && other.inputs.contains(&sum_out)
            })
    })
}

fn is_dual_contraction_grad_dag(nodes: &[ProblemNode]) -> bool {
    let all_allowed = nodes.iter().all(|node| {
        node.problem.as_contract().is_some()
            || node.problem.as_map().is_some()
            || is_grad_row_sum(node, nodes)
    });
    if !all_allowed {
        return false;
    }
    let contractions = nodes
        .iter()
        .filter(|node| node.problem.as_contract().is_some())
        .count();
    let has_exp2 = nodes
        .iter()
        .any(|node| node.problem.as_map() == Some(MapOp::Exp2));
    has_exp2 && contractions >= 3
}

fn group_by_structure(nodes: Vec<ProblemNode>, operands: &[OperandSpec]) -> Vec<Vec<ProblemNode>> {
    if is_dual_contraction_grad_dag(&nodes) {
        return vec![nodes];
    }
    let node_count = nodes.len();
    let mut groups: Vec<Vec<ProblemNode>> = Vec::with_capacity(1);
    let mut current_shape: Option<StageShape> = None;
    let mut remaining = nodes.into_iter();
    while let Some(node) = remaining.next() {
        current_shape = append_node_to_groups(
            &mut groups,
            current_shape,
            node,
            remaining.as_slice(),
            operands,
            node_count,
        );
    }
    groups
}

fn append_node_to_groups(
    groups: &mut Vec<Vec<ProblemNode>>,
    current_shape: Option<StageShape>,
    node: ProblemNode,
    remaining: &[ProblemNode],
    operands: &[OperandSpec],
    node_count: usize,
) -> Option<StageShape> {
    let node_shape = classify_node(&node.problem);
    let bridge = node.problem.is_streaming_bridge();
    let full_max_abs = is_full_space_max_abs(&node, operands);
    let current_has_row_epilogue = full_max_abs
        && groups.last().is_some_and(|group| {
            node.inputs
                .first()
                .is_some_and(|&input| has_row_epilogue_output(group, input, operands))
        });
    let dual_reduction = current_shape == Some(StageShape::Reduction)
        && node_shape == StageShape::Reduction
        && !full_max_abs
        && groups
            .last()
            .is_some_and(|group| can_fuse_dual_reduction(group, &node, remaining, operands));
    let quantize_to = node
        .problem
        .as_map()
        .and_then(MapOp::quantize_target)
        .is_some();
    if let Some(merged) = current_shape.and_then(|shape| {
        try_merge(
            shape,
            node_shape,
            bridge,
            full_max_abs,
            current_has_row_epilogue,
            dual_reduction,
            quantize_to,
        )
    }) && let Some(current) = groups.last_mut()
    {
        current.push(node);
        return Some(merged);
    }
    let capacity = match groups.is_empty() {
        true => node_count,
        false => 1,
    };
    let mut stage_nodes = Vec::with_capacity(capacity);
    stage_nodes.push(node);
    groups.push(stage_nodes);
    Some(node_shape)
}

fn can_fuse_dual_reduction(
    group: &[ProblemNode],
    incoming: &ProblemNode,
    remaining: &[ProblemNode],
    operands: &[OperandSpec],
) -> bool {
    let Some((r2, r2_out)) = sole_static_reduce(incoming) else {
        return false;
    };
    let (Algebra::Monoid(_), [d2]) = (r2.algebra, r2.dims) else {
        return false;
    };
    let Some(r1_idx) = group
        .iter()
        .position(|node| node.problem.is_non_selection_reduce())
    else {
        return false;
    };
    let Some((r1, r1_out)) = sole_static_reduce(&group[r1_idx]) else {
        return false;
    };
    let (Algebra::Monoid(_), [d1]) = (r1.algebra, r1.dims) else {
        return false;
    };
    if d1 != d2 {
        return false;
    }
    let (Some(&r1_in), Some(&r2_in)) = (group[r1_idx].inputs.first(), incoming.inputs.first())
    else {
        return false;
    };
    let (Some(r1_in_spec), Some(r2_in_spec), Some(r1_out_spec), Some(r2_out_spec)) = (
        find_spec(operands, r1_in, |spec| spec.id),
        find_spec(operands, r2_in, |spec| spec.id),
        find_spec(operands, r1_out, |spec| spec.id),
        find_spec(operands, r2_out, |spec| spec.id),
    ) else {
        return false;
    };
    let Some((&last_dim, reduced_dims)) = r1_in_spec.dims.split_last() else {
        return false;
    };
    let direct_matching_rows = r1_in_spec.projection == ProjectionKind::Direct
        && r2_in_spec.projection == ProjectionKind::Direct
        && last_dim == *d1
        && r2_in_spec.dims == r1_in_spec.dims
        && r1_out_spec.dims.as_slice() == reduced_dims
        && r2_out_spec.dims.as_slice() == reduced_dims;
    let has_mid_map = group[r1_idx + 1..]
        .iter()
        .any(|node| node.problem.as_map().is_some() && node.outputs.contains(&r2_in));
    direct_matching_rows
        && has_mid_map
        && has_downstream_row_epilogue(r2_out, &r1_in_spec.dims, remaining, operands)
}

fn has_downstream_row_epilogue(
    r2_out: TensorId,
    row_dims: &[Dimension],
    remaining: &[ProblemNode],
    operands: &[OperandSpec],
) -> bool {
    let mut tainted = IdSet::new();
    tainted.insert(r2_out.index());
    for later in remaining {
        if later.problem.as_map().is_none() {
            break;
        }
        if !later.inputs.iter().any(|id| tainted.contains(id.index())) {
            continue;
        }
        for &out_id in &later.outputs {
            if find_spec(operands, out_id, |spec| spec.id)
                .is_some_and(|spec| spec.dims.as_slice() == row_dims)
            {
                return true;
            }
            tainted.insert(out_id.index());
        }
    }
    false
}

fn has_row_epilogue_output(
    group: &[ProblemNode],
    max_abs_input: TensorId,
    operands: &[OperandSpec],
) -> bool {
    let Some(reduce_idx) = group
        .iter()
        .rposition(|node| node.problem.is_non_selection_reduce())
    else {
        return false;
    };
    let Some(reduce_out) = group[reduce_idx].sole_output() else {
        return false;
    };
    let Some(reduce_rank) =
        find_spec(operands, reduce_out, |spec| spec.id).map(|spec| spec.dims.len())
    else {
        return false;
    };
    let Some(input_rank) =
        find_spec(operands, max_abs_input, |spec| spec.id).map(|spec| spec.dims.len())
    else {
        return false;
    };
    if input_rank <= reduce_rank {
        return false;
    }
    group[reduce_idx + 1..]
        .iter()
        .any(|node| node.problem.as_map().is_some() && node.outputs.contains(&max_abs_input))
}

fn try_merge(
    current: StageShape,
    incoming: StageShape,
    incoming_streaming_bridge: bool,
    incoming_full_space_max_abs: bool,
    current_has_row_epilogue: bool,
    incoming_dual_reduction: bool,
    incoming_quantize_to: bool,
) -> Option<StageShape> {
    match (current, incoming) {
        (StageShape::Pointwise, StageShape::Pointwise) => Some(StageShape::Pointwise),
        (StageShape::Pointwise, StageShape::Reduction) => Some(StageShape::Reduction),
        (StageShape::Reduction, StageShape::Pointwise) => Some(StageShape::Reduction),
        (StageShape::Reduction, StageShape::Reduction)
            if incoming_full_space_max_abs && current_has_row_epilogue =>
        {
            Some(StageShape::ClosedReduction)
        }
        (StageShape::Reduction, StageShape::Reduction) if incoming_dual_reduction => {
            Some(StageShape::DualReduction)
        }
        (StageShape::DualReduction, StageShape::Pointwise) => Some(StageShape::DualReduction),
        (StageShape::DualReduction, StageShape::Reduction)
            if incoming_full_space_max_abs && current_has_row_epilogue =>
        {
            Some(StageShape::ClosedReduction)
        }
        (StageShape::Contraction, StageShape::Pointwise) => Some(StageShape::Contraction),
        (StageShape::BridgedContraction, StageShape::Pointwise) => {
            Some(StageShape::BridgedContraction)
        }
        (StageShape::DualContraction, StageShape::Pointwise) => Some(StageShape::DualContraction),
        (StageShape::Contraction, StageShape::Reduction) if incoming_streaming_bridge => {
            Some(StageShape::BridgedContraction)
        }
        (StageShape::BridgedContraction, StageShape::Reduction) if incoming_streaming_bridge => {
            Some(StageShape::BridgedContraction)
        }
        (StageShape::DualContraction, StageShape::Reduction) if incoming_streaming_bridge => {
            Some(StageShape::DualContraction)
        }
        (StageShape::Contraction, StageShape::Reduction) if incoming_full_space_max_abs => {
            Some(StageShape::ClosedContraction)
        }
        (StageShape::ClosedContraction, StageShape::Pointwise) if incoming_quantize_to => {
            Some(StageShape::ClosedContraction)
        }
        (StageShape::BridgedContraction, StageShape::Contraction) => {
            Some(StageShape::DualContraction)
        }
        _ => None,
    }
}

fn build_stage_plans(
    space: Space,
    operands: Vec<OperandSpec>,
    external_outputs: &[TensorId],
    groups: Vec<Vec<ProblemNode>>,
    bindings: &[OperandBindingSpec],
    dynamic_dims: Vec<Dimension>,
) -> Vec<StagePlan> {
    let external_set = id_set_from_tensors(external_outputs);
    match <[Vec<ProblemNode>; 1]>::try_from(groups) {
        Ok([nodes]) => vec![build_single_stage(
            space,
            nodes,
            &external_set,
            operands,
            bindings,
            dynamic_dims,
        )],
        Err(groups) => build_multi_stage_plans(
            space,
            operands,
            &external_set,
            groups,
            bindings,
            dynamic_dims,
        ),
    }
}

fn build_multi_stage_plans(
    space: Space,
    operands: Vec<OperandSpec>,
    external_set: &IdSet,
    groups: Vec<Vec<ProblemNode>>,
    bindings: &[OperandBindingSpec],
    dynamic_dims: Vec<Dimension>,
) -> Vec<StagePlan> {
    let consumers = collect_later_consumers(&groups, &operands);
    groups
        .into_iter()
        .enumerate()
        .map(|(stage_index, nodes)| {
            build_one_stage(
                space.clone(),
                nodes,
                stage_index,
                external_set,
                &consumers,
                &operands,
                bindings,
                dynamic_dims.clone(),
            )
        })
        .collect()
}

fn build_single_stage(
    space: Space,
    nodes: Vec<ProblemNode>,
    external_outputs: &IdSet,
    mut operands: Vec<OperandSpec>,
    bindings: &[OperandBindingSpec],
    dynamic_dims: Vec<Dimension>,
) -> StagePlan {
    let produced = produced_ids(&nodes);
    let inputs = collect_stage_inputs(&nodes, &produced, &operands);
    let outputs = collect_stage_outputs(&nodes, external_outputs, None);
    retain_stage_operands(&nodes, &inputs, &outputs, &mut operands);
    let stage_bindings = collect_stage_bindings(&operands, bindings);
    StagePlan {
        problem: StageProblem::new(space, operands, nodes, inputs, outputs, dynamic_dims),
        scratch: Vec::new(),
        bindings: stage_bindings,
        sink_contract: None,
    }
}

fn expand_projection_aux_once(
    operands: &[OperandSpec],
    touched: &mut IdSet,
    on_aux: &mut impl FnMut(TensorId),
) -> bool {
    let mut added = false;
    for spec in operands {
        let Some(aux) = spec.projection.auxiliary_tensor() else {
            continue;
        };
        if !touched.contains(spec.id.index()) {
            continue;
        }
        on_aux(aux);
        added |= touched.insert(aux.index());
    }
    added
}

fn expand_projection_aux(
    operands: &[OperandSpec],
    touched: &mut IdSet,
    mut on_aux: impl FnMut(TensorId),
) {
    while expand_projection_aux_once(operands, touched, &mut on_aux) {}
}

fn mark_one_node_tensors(
    node: &ProblemNode,
    touched: &mut IdSet,
    on_read: &mut impl FnMut(TensorId),
) {
    for input in node
        .inputs
        .iter()
        .copied()
        .chain(node.problem.auxiliary_tensor())
    {
        touched.insert(input.index());
        on_read(input);
    }
    touched.extend(node.outputs.iter().map(TensorId::index));
}

fn mark_node_tensors(
    nodes: &[ProblemNode],
    touched: &mut IdSet,
    mut on_read: impl FnMut(TensorId),
) {
    for node in nodes {
        mark_one_node_tensors(node, touched, &mut on_read);
    }
}

fn stage_used_ids(
    nodes: &[ProblemNode],
    inputs: &[TensorId],
    outputs: &[TensorId],
    operands: &[OperandSpec],
) -> IdSet {
    let mut used: IdSet = inputs.iter().chain(outputs).map(TensorId::index).collect();
    mark_node_tensors(nodes, &mut used, |_| {});
    expand_projection_aux(operands, &mut used, |_| {});
    used
}

fn retain_stage_operands(
    nodes: &[ProblemNode],
    inputs: &[TensorId],
    outputs: &[TensorId],
    operands: &mut Vec<OperandSpec>,
) {
    let used = stage_used_ids(nodes, inputs, outputs, operands);
    operands.retain(|spec| used.contains(spec.id.index()));
}

fn stage_reads(nodes: &[ProblemNode], operands: &[OperandSpec]) -> IdSet {
    let mut reads = IdSet::new();
    let mut touched = IdSet::new();
    mark_node_tensors(nodes, &mut touched, |id| {
        reads.insert(id.index());
    });
    expand_projection_aux(operands, &mut touched, |aux| {
        reads.insert(aux.index());
    });
    reads
}

fn collect_later_consumers(groups: &[Vec<ProblemNode>], operands: &[OperandSpec]) -> Vec<IdSet> {
    let mut read_by_stage: Vec<IdSet> = groups
        .iter()
        .map(|nodes| stage_reads(nodes, operands))
        .collect();
    for index in (0..read_by_stage.len().saturating_sub(1)).rev() {
        let (head, tail) = read_by_stage.split_at_mut(index + 1);
        head[index].union_from(&tail[0]);
    }
    read_by_stage
}

#[allow(
    clippy::too_many_arguments,
    reason = "single-stage builder taking shared space, nodes, boundary sets, operands, bindings, and dynamic dims"
)]
fn build_one_stage(
    space: Space,
    nodes: Vec<ProblemNode>,
    stage_index: usize,
    external_outputs: &IdSet,
    later_reads: &[IdSet],
    operands: &[OperandSpec],
    bindings: &[OperandBindingSpec],
    dynamic_dims: Vec<Dimension>,
) -> StagePlan {
    let produced = produced_ids(&nodes);
    let inputs = collect_stage_inputs(&nodes, &produced, operands);
    let reads_after = later_reads.get(stage_index + 1);
    let outputs = collect_stage_outputs(&nodes, external_outputs, reads_after);
    let scratch = reads_after
        .map(|_| {
            collect_inter_stage_scratch(
                &space,
                &inputs,
                &outputs,
                external_outputs,
                operands,
                bindings,
            )
        })
        .unwrap_or_default();
    let stage_operands = collect_stage_operands(&nodes, &inputs, &outputs, operands);
    let stage_bindings = collect_stage_bindings(&stage_operands, bindings);
    StagePlan {
        problem: StageProblem::new(space, stage_operands, nodes, inputs, outputs, dynamic_dims),
        scratch,
        bindings: stage_bindings,
        sink_contract: None,
    }
}

fn collect_stage_operands(
    nodes: &[ProblemNode],
    inputs: &[TensorId],
    outputs: &[TensorId],
    operands: &[OperandSpec],
) -> Vec<OperandSpec> {
    let used = stage_used_ids(nodes, inputs, outputs, operands);
    operands
        .iter()
        .filter(|spec| used.contains(spec.id.index()))
        .cloned()
        .collect()
}

fn collect_stage_inputs(
    nodes: &[ProblemNode],
    produced: &IdSet,
    operands: &[OperandSpec],
) -> Vec<TensorId> {
    let mut seen = IdSet::new();
    let mut touched = IdSet::new();
    let mut inputs = Vec::new();
    let mut record_external = |id: TensorId| {
        let index = id.index();
        if !produced.contains(index) && seen.insert(index) {
            inputs.push(id);
        }
    };
    mark_node_tensors(nodes, &mut touched, &mut record_external);
    expand_projection_aux(operands, &mut touched, record_external);
    inputs
}

fn collect_stage_outputs(
    nodes: &[ProblemNode],
    external_outputs: &IdSet,
    reads_after: Option<&IdSet>,
) -> Vec<TensorId> {
    let mut seen = IdSet::new();
    nodes
        .iter()
        .flat_map(|node| node.outputs.iter().copied())
        .filter(|output| {
            let index = output.index();
            (external_outputs.contains(index) || reads_after.is_some_and(|set| set.contains(index)))
                && seen.insert(index)
        })
        .collect()
}

fn inter_stage_scratch_for(
    space: &Space,
    output: TensorId,
    external_outputs: &IdSet,
    operands: &[OperandSpec],
    bindings: &[OperandBindingSpec],
    fallback_elem: ElemType,
) -> Option<ScratchSpec> {
    if external_outputs.contains(output.index()) {
        return None;
    }
    let spec = find_spec(operands, output, |spec| spec.id)?;
    let element_count = static_element_count(space, &spec.dims)?;
    let elem =
        find_spec(bindings, output, |spec| spec.id).map_or(fallback_elem, |spec| spec.storage_elem);
    Some(ScratchSpec {
        elem,
        element_count,
        alignment_bytes: elem.size().max(1),
        zero_initialized: false,
        is_arrival_counter: false,
    })
}

fn collect_inter_stage_scratch(
    space: &Space,
    inputs: &[TensorId],
    outputs: &[TensorId],
    external_outputs: &IdSet,
    operands: &[OperandSpec],
    bindings: &[OperandBindingSpec],
) -> Vec<ScratchSpec> {
    let fallback_elem = inputs
        .iter()
        .find_map(|&id| find_spec(bindings, id, |spec| spec.id).map(|spec| spec.storage_elem))
        .unwrap_or(ElemType::Float(FloatKind::F32));
    outputs
        .iter()
        .copied()
        .filter_map(|output| {
            inter_stage_scratch_for(
                space,
                output,
                external_outputs,
                operands,
                bindings,
                fallback_elem,
            )
        })
        .collect()
}

fn static_element_count(space: &Space, dims: &[Dimension]) -> Option<usize> {
    dims.iter().try_fold(1usize, |count, &dim| {
        (!space.is_dynamic(dim)).then(|| count.saturating_mul(space.extent(dim)))
    })
}

fn collect_stage_bindings(
    stage_operands: &[OperandSpec],
    bindings: &[OperandBindingSpec],
) -> Vec<OperandBindingSpec> {
    let mut seen = IdSet::new();
    stage_operands
        .iter()
        .filter(|operand| seen.insert(operand.id.index()))
        .filter_map(|operand| find_spec(bindings, operand.id, |spec| spec.id).copied())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::{Dimension, Monoid, Semiring, Space};
    use cubek_std::layout::ColumnRoles;
    use cubek_std::operand::ProjectionKind;

    use crate::planning::ProblemCompositionParts;
    use crate::problem::MapOp;

    const M: Dimension = Dimension(0);
    const N: Dimension = Dimension(1);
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
    fn fuses_map_reduce_map_into_single_reduction_stage() {
        let comp = ProblemComposition::from_parts(ProblemCompositionParts {
            space: Space::new(&[(M, 4), (K, 8)]),
            operands: vec![
                f32_operand(0, &[M, K]),
                f32_operand(1, &[M, K]),
                f32_operand(2, &[M]),
                f32_operand(3, &[M, K]),
            ],
            nodes: vec![
                ProblemNode {
                    id: NodeId::new(0),
                    problem: ElementaryProblem::Map(MapOp::Mul),
                    inputs: vec![TensorId::new(0), TensorId::new(0)],
                    outputs: vec![TensorId::new(1)],
                    subspace_dims: vec![M, K],
                },
                ProblemNode {
                    id: NodeId::new(1),
                    problem: ElementaryProblem::Reduce {
                        algebra: Algebra::Monoid(Monoid::Sum),
                        dims: vec![K],
                        runtime_k_input: None,
                    },
                    inputs: vec![TensorId::new(1)],
                    outputs: vec![TensorId::new(2)],
                    subspace_dims: vec![M, K],
                },
                ProblemNode {
                    id: NodeId::new(2),
                    problem: ElementaryProblem::Map(MapOp::Mul),
                    inputs: vec![TensorId::new(0), TensorId::new(2)],
                    outputs: vec![TensorId::new(3)],
                    subspace_dims: vec![M, K],
                },
            ],
            inputs: vec![TensorId::new(0)],
            outputs: vec![TensorId::new(3)],
            dynamic_dims: vec![],
        });
        let stages = CompositionFuser::new().fuse(comp, &[]);
        assert_eq!(stages.len(), 1);
        assert!(stages[0].problem.has_reduction());
        assert!(!stages[0].problem.has_contraction());
    }

    #[test]
    fn splits_two_contractions_into_two_stages() {
        let f32_elem = ElemType::Float(FloatKind::F32);
        let comp = ProblemComposition::from_parts(ProblemCompositionParts {
            space: Space::new(&[(M, 4), (N, 4), (K, 4)]),
            operands: vec![
                f32_operand(0, &[M, K]),
                f32_operand(1, &[K, N]),
                f32_operand(2, &[M, N]),
                f32_operand(3, &[N, K]),
                f32_operand(4, &[M, K]),
            ],
            nodes: vec![
                ProblemNode {
                    id: NodeId::new(0),
                    problem: ElementaryProblem::Contract {
                        semiring: Semiring::SumProd,
                        dims: vec![K],
                        accum_elem: f32_elem,
                    },
                    inputs: vec![TensorId::new(0), TensorId::new(1)],
                    outputs: vec![TensorId::new(2)],
                    subspace_dims: vec![M, N, K],
                },
                ProblemNode {
                    id: NodeId::new(1),
                    problem: ElementaryProblem::Contract {
                        semiring: Semiring::SumProd,
                        dims: vec![N],
                        accum_elem: f32_elem,
                    },
                    inputs: vec![TensorId::new(2), TensorId::new(3)],
                    outputs: vec![TensorId::new(4)],
                    subspace_dims: vec![M, N, K],
                },
            ],
            inputs: vec![TensorId::new(0), TensorId::new(1), TensorId::new(3)],
            outputs: vec![TensorId::new(4)],
            dynamic_dims: vec![],
        });
        let stages = CompositionFuser::new().fuse(comp, &[]);
        assert_eq!(stages.len(), 2);
        assert!(stages[0].problem.has_contraction());
        assert!(stages[1].problem.has_contraction());
    }

    #[test]
    fn splits_reduce_contract_reduce_into_three_stages() {
        let f32_elem = ElemType::Float(FloatKind::F32);
        let comp = ProblemComposition::from_parts(ProblemCompositionParts {
            space: Space::new(&[(M, 4), (N, 4), (K, 4)]),
            operands: vec![
                f32_operand(0, &[M, K]),
                f32_operand(1, &[M]),
                f32_operand(2, &[K, N]),
                f32_operand(3, &[M, N]),
                f32_operand(4, &[M]),
            ],
            nodes: vec![
                ProblemNode {
                    id: NodeId::new(0),
                    problem: ElementaryProblem::Reduce {
                        algebra: Algebra::Monoid(Monoid::Max),
                        dims: vec![K],
                        runtime_k_input: None,
                    },
                    inputs: vec![TensorId::new(0)],
                    outputs: vec![TensorId::new(1)],
                    subspace_dims: vec![M, K],
                },
                ProblemNode {
                    id: NodeId::new(1),
                    problem: ElementaryProblem::Contract {
                        semiring: Semiring::SumProd,
                        dims: vec![K],
                        accum_elem: f32_elem,
                    },
                    inputs: vec![TensorId::new(1), TensorId::new(2)],
                    outputs: vec![TensorId::new(3)],
                    subspace_dims: vec![M, N, K],
                },
                ProblemNode {
                    id: NodeId::new(2),
                    problem: ElementaryProblem::Reduce {
                        algebra: Algebra::Monoid(Monoid::Sum),
                        dims: vec![N],
                        runtime_k_input: None,
                    },
                    inputs: vec![TensorId::new(3)],
                    outputs: vec![TensorId::new(4)],
                    subspace_dims: vec![M, N],
                },
            ],
            inputs: vec![TensorId::new(0), TensorId::new(2)],
            outputs: vec![TensorId::new(4)],
            dynamic_dims: vec![],
        });
        let stages = CompositionFuser::new().fuse(comp, &[]);
        assert_eq!(stages.len(), 3);
        assert!(stages[0].problem.has_reduction());
        assert!(stages[1].problem.has_contraction());
        assert!(stages[2].problem.has_reduction());
    }

    #[test]
    fn fuses_dual_contraction_with_streaming_bridge() {
        let f32_elem = ElemType::Float(FloatKind::F32);
        let comp = ProblemComposition::from_parts(ProblemCompositionParts {
            space: Space::new(&[(M, 4), (N, 4), (K, 4)]),
            operands: vec![
                f32_operand(0, &[M, K]),
                f32_operand(1, &[K, N]),
                f32_operand(2, &[M, N]),
                f32_operand(3, &[M, N]),
                f32_operand(4, &[N, K]),
                f32_operand(5, &[M, K]),
            ],
            nodes: vec![
                ProblemNode {
                    id: NodeId::new(0),
                    problem: ElementaryProblem::Contract {
                        semiring: Semiring::SumProd,
                        dims: vec![K],
                        accum_elem: f32_elem,
                    },
                    inputs: vec![TensorId::new(0), TensorId::new(1)],
                    outputs: vec![TensorId::new(2)],
                    subspace_dims: vec![M, N, K],
                },
                ProblemNode {
                    id: NodeId::new(1),
                    problem: ElementaryProblem::Reduce {
                        algebra: Algebra::OnlineSoftmax,
                        dims: vec![N],
                        runtime_k_input: None,
                    },
                    inputs: vec![TensorId::new(2)],
                    outputs: vec![TensorId::new(3)],
                    subspace_dims: vec![M, N],
                },
                ProblemNode {
                    id: NodeId::new(2),
                    problem: ElementaryProblem::Contract {
                        semiring: Semiring::SumProd,
                        dims: vec![N],
                        accum_elem: f32_elem,
                    },
                    inputs: vec![TensorId::new(3), TensorId::new(4)],
                    outputs: vec![TensorId::new(5)],
                    subspace_dims: vec![M, N, K],
                },
            ],
            inputs: vec![TensorId::new(0), TensorId::new(1), TensorId::new(4)],
            outputs: vec![TensorId::new(5)],
            dynamic_dims: vec![],
        });
        let stages = CompositionFuser::new().fuse(comp, &[]);
        assert_eq!(stages.len(), 1);
        assert!(stages[0].problem.has_dual_contraction());
    }

    #[test]
    fn single_node_fast_path_filters_unused_operands_and_deduplicates_inputs() {
        let comp = ProblemComposition::from_parts(ProblemCompositionParts {
            space: Space::new(&[(M, 4)]),
            operands: vec![
                f32_operand(70, &[M]),
                f32_operand(80, &[M]),
                f32_operand(90, &[M]),
            ],
            nodes: vec![ProblemNode {
                id: NodeId::new(100),
                problem: ElementaryProblem::Map(MapOp::Mul),
                inputs: vec![TensorId::new(70), TensorId::new(70)],
                outputs: vec![TensorId::new(80)],
                subspace_dims: vec![M],
            }],
            inputs: vec![TensorId::new(70)],
            outputs: vec![TensorId::new(80)],
            dynamic_dims: vec![],
        });
        let stages = CompositionFuser::new().fuse(comp, &[]);
        assert_eq!(stages.len(), 1);
        assert_eq!(stages[0].problem.inputs(), &[TensorId::new(70)]);
        assert_eq!(stages[0].problem.outputs(), &[TensorId::new(80)]);
        let operand_ids: Vec<TensorId> =
            stages[0].problem.operands().iter().map(|o| o.id).collect();
        assert_eq!(operand_ids, vec![TensorId::new(70), TensorId::new(80)]);
        assert!(stages[0].scratch.is_empty());
    }

    #[test]
    fn preserves_kahn_order_for_out_of_order_and_large_graphs() {
        // Out-of-order: [0, 1(dep 0), 2] -> Kahn order [0, 2, 1].
        let comp = ProblemComposition::from_parts(ProblemCompositionParts {
            space: Space::new(&[(M, 4)]),
            operands: vec![
                f32_operand(0, &[M]),
                f32_operand(1, &[M]),
                f32_operand(2, &[M]),
                f32_operand(3, &[M]),
            ],
            nodes: vec![
                ProblemNode {
                    id: NodeId::new(10),
                    problem: ElementaryProblem::Map(MapOp::Silu),
                    inputs: vec![TensorId::new(0)],
                    outputs: vec![TensorId::new(1)],
                    subspace_dims: vec![M],
                },
                ProblemNode {
                    id: NodeId::new(20),
                    problem: ElementaryProblem::Map(MapOp::Exp2),
                    inputs: vec![TensorId::new(1)],
                    outputs: vec![TensorId::new(2)],
                    subspace_dims: vec![M],
                },
                ProblemNode {
                    id: NodeId::new(30),
                    problem: ElementaryProblem::Map(MapOp::Silu),
                    inputs: vec![TensorId::new(0)],
                    outputs: vec![TensorId::new(3)],
                    subspace_dims: vec![M],
                },
            ],
            inputs: vec![TensorId::new(0)],
            outputs: vec![TensorId::new(2), TensorId::new(3)],
            dynamic_dims: vec![],
        });
        let stages = CompositionFuser::new().fuse(comp, &[]);
        let ids: Vec<NodeId> = stages[0].problem.nodes().iter().map(|n| n.id).collect();
        assert_eq!(ids, vec![NodeId::new(10), NodeId::new(30), NodeId::new(20)]);

        // Reverse chain of 40 nodes (> 32 inline limit) exercises heap path.
        let count = 40u16;
        let operands: Vec<OperandSpec> = (0..=count).map(|i| f32_operand(i + 50, &[M])).collect();
        let nodes: Vec<ProblemNode> = (0..count)
            .rev()
            .map(|i| ProblemNode {
                id: NodeId::new(i + 100),
                problem: ElementaryProblem::Map(MapOp::Silu),
                inputs: vec![TensorId::new(i + 50)],
                outputs: vec![TensorId::new(i + 51)],
                subspace_dims: vec![M],
            })
            .collect();
        let large = ProblemComposition::from_parts(ProblemCompositionParts {
            space: Space::new(&[(M, 4)]),
            operands,
            nodes,
            inputs: vec![TensorId::new(50)],
            outputs: vec![TensorId::new(count + 50)],
            dynamic_dims: vec![],
        });
        let stages = CompositionFuser::new().fuse(large, &[]);
        let ids: Vec<u16> = stages[0]
            .problem
            .nodes()
            .iter()
            .map(|n| n.id.index() as u16)
            .collect();
        assert_eq!(ids, (100..100 + count).collect::<Vec<_>>());
    }

    #[test]
    fn fuses_contract_map_chain_into_single_contraction_stage() {
        const S: Dimension = Dimension(3);
        let mut comp = ProblemComposition::new(Space::new(&[(M, 16), (S, 2), (N, 64), (K, 128)]));
        let lhs = comp.input(&[M, K]);
        let rhs = comp.input(&[K, S, N]);
        let proj = comp.contract(lhs, rhs, Semiring::SumProd, &[K]);
        let gate = comp.restrict(proj, S, 0);
        let up = comp.restrict(proj, S, 1);
        let silu = comp.map(MapOp::Silu, &[gate]);
        let gated = comp.map(MapOp::Mul, &[silu, up]);
        comp.output(gated);

        let stages = CompositionFuser::new().fuse(comp, &[]);
        assert_eq!(stages.len(), 1);
        assert!(stages[0].problem.has_contraction());
        assert!(!stages[0].problem.has_reduction());
        assert!(!stages[0].problem.has_quantize());
    }

    #[test]
    fn fuses_contract_map_and_full_space_max_abs_into_single_stage() {
        const S: Dimension = Dimension(3);
        let mut comp = ProblemComposition::new(Space::new(&[(M, 16), (S, 2), (N, 64), (K, 128)]));
        let lhs = comp.input(&[M, K]);
        let rhs = comp.input(&[K, S, N]);
        let proj = comp.contract(lhs, rhs, Semiring::SumProd, &[K]);
        let gate = comp.restrict(proj, S, 0);
        let up = comp.restrict(proj, S, 1);
        let silu = comp.map(MapOp::Silu, &[gate]);
        let gated = comp.map(MapOp::Mul, &[silu, up]);
        let amax = comp.reduce(gated, Algebra::MaxAbs, &[M, N]);
        comp.output(gated);
        comp.output(amax);

        let stages = CompositionFuser::new().fuse(comp, &[]);
        assert_eq!(stages.len(), 1);
        assert!(stages[0].problem.has_contraction());
        assert!(stages[0].problem.has_reduction());
        assert_eq!(stages[0].problem.outputs(), &[gated, amax]);
    }

    #[test]
    fn fuses_contract_map_and_quantize_to_nvfp4_into_single_stage() {
        use cubecl::quant::scheme::QuantScheme;
        const S: Dimension = Dimension(3);
        let mut comp = ProblemComposition::new(Space::new(&[(M, 16), (S, 2), (N, 64), (K, 128)]));
        let lhs = comp.input(&[M, K]);
        let rhs = comp.input(&[K, S, N]);
        let proj = comp.contract(lhs, rhs, Semiring::SumProd, &[K]);
        let gate = comp.restrict(proj, S, 0);
        let up = comp.restrict(proj, S, 1);
        let silu = comp.map(MapOp::Silu, &[gate]);
        let gated = comp.map(MapOp::Mul, &[silu, up]);
        let quant = comp.map(
            MapOp::QuantizeTo {
                target_scheme: QuantScheme::nvfp4(),
            },
            &[gated],
        );
        comp.output(quant);

        let stages = CompositionFuser::new().fuse(comp, &[]);
        assert_eq!(stages.len(), 1);
        assert!(stages[0].problem.has_contraction());
        assert!(stages[0].problem.has_quantize());
    }

    #[test]
    fn splits_contract_followed_by_non_amax_or_partial_max_abs_reduction() {
        let mut comp_sum = ProblemComposition::new(Space::new(&[(M, 16), (N, 64), (K, 128)]));
        let lhs = comp_sum.input(&[M, K]);
        let rhs = comp_sum.input(&[K, N]);
        let prod = comp_sum.contract(lhs, rhs, Semiring::SumProd, &[K]);
        let sum = comp_sum.reduce(prod, Algebra::Monoid(Monoid::Sum), &[M, N]);
        comp_sum.output(sum);
        let stages = CompositionFuser::new().fuse(comp_sum, &[]);
        assert_eq!(stages.len(), 2);
        assert!(stages[0].problem.has_contraction());
        assert!(stages[1].problem.has_reduction());

        let mut comp_partial_amax =
            ProblemComposition::new(Space::new(&[(M, 16), (N, 64), (K, 128)]));
        let lhs = comp_partial_amax.input(&[M, K]);
        let rhs = comp_partial_amax.input(&[K, N]);
        let prod = comp_partial_amax.contract(lhs, rhs, Semiring::SumProd, &[K]);
        let row_amax = comp_partial_amax.reduce(prod, Algebra::MaxAbs, &[N]);
        comp_partial_amax.output(row_amax);
        let stages = CompositionFuser::new().fuse(comp_partial_amax, &[]);
        assert_eq!(stages.len(), 2);
        assert!(stages[0].problem.has_contraction());
        assert!(stages[1].problem.has_reduction());
    }

    #[test]
    fn does_not_merge_trailing_ops_after_fused_full_space_max_abs() {
        let mut comp = ProblemComposition::new(Space::new(&[(M, 16), (N, 64), (K, 128)]));
        let lhs = comp.input(&[M, K]);
        let rhs = comp.input(&[K, N]);
        let prod = comp.contract(lhs, rhs, Semiring::SumProd, &[K]);
        let amax = comp.reduce(prod, Algebra::MaxAbs, &[M, N]);
        let scaled = comp.map(MapOp::Silu, &[amax]);
        comp.output(scaled);
        let stages = CompositionFuser::new().fuse(comp, &[]);
        assert_eq!(stages.len(), 2);
        assert!(stages[0].problem.has_contraction());
        assert!(stages[1].problem.is_pointwise());
    }

    #[test]
    fn fuses_two_input_row_reduce_with_side_output_and_full_space_max_abs() {
        let mut comp = ProblemComposition::new(Space::new(&[(M, 8), (K, 128)]));
        let x = comp.input(&[M, K]);
        let residual = comp.input(&[M, K]);
        let weight = comp.input(&[K]);
        let eps = comp.scalar();
        let added = comp.map(MapOp::Add, &[x, residual]);
        let sq = comp.map(MapOp::Mul, &[added, added]);
        let sum = comp.reduce(sq, Algebra::Monoid(Monoid::Sum), &[K]);
        let mean = comp.map(MapOp::DivExtent { dim: K }, &[sum]);
        let rsqrt = comp.map(MapOp::RsqrtEps, &[mean, eps]);
        let norm = comp.map(MapOp::Mul, &[added, rsqrt]);
        let out = comp.map(MapOp::Mul, &[norm, weight]);
        let amax = comp.reduce(out, Algebra::MaxAbs, &[M, K]);
        comp.output(added).output(out).output(amax);

        let stages = CompositionFuser::new().fuse(comp, &[]);
        assert_eq!(stages.len(), 1);
        assert!(stages[0].problem.has_reduction());
        assert_eq!(stages[0].problem.outputs(), &[added, out, amax]);
    }

    #[test]
    fn splits_partial_max_abs_after_row_reduction() {
        let mut partial_comp = ProblemComposition::new(Space::new(&[(M, 8), (K, 128)]));
        let x = partial_comp.input(&[M, K]);
        let row_max = partial_comp.reduce(x, Algebra::Monoid(Monoid::Max), &[K]);
        let centered = partial_comp.map(MapOp::Sub, &[x, row_max]);
        let row_amax = partial_comp.reduce(centered, Algebra::MaxAbs, &[K]);
        partial_comp.output(row_amax);
        let partial_stages = CompositionFuser::new().fuse(partial_comp, &[]);
        assert_eq!(partial_stages.len(), 2);
    }

    #[test]
    fn splits_trailing_ops_after_closed_reduction() {
        let mut trailing_comp = ProblemComposition::new(Space::new(&[(M, 8), (K, 128)]));
        let x = trailing_comp.input(&[M, K]);
        let row_max = trailing_comp.reduce(x, Algebra::Monoid(Monoid::Max), &[K]);
        let centered = trailing_comp.map(MapOp::Sub, &[x, row_max]);
        let amax = trailing_comp.reduce(centered, Algebra::MaxAbs, &[M, K]);
        let post = trailing_comp.map(MapOp::Silu, &[amax]);
        trailing_comp.output(centered).output(post);
        let trailing_stages = CompositionFuser::new().fuse(trailing_comp, &[]);
        assert_eq!(trailing_stages.len(), 2);
        assert!(trailing_stages[0].problem.has_reduction());
        assert!(trailing_stages[1].problem.is_pointwise());
    }

    #[test]
    fn splits_standalone_reduce_followed_by_full_space_max_abs() {
        let mut comp = ProblemComposition::new(Space::new(&[(M, 8), (K, 128)]));
        let x = comp.input(&[M, K]);
        let sum = comp.reduce(x, Algebra::Monoid(Monoid::Sum), &[K]);
        let amax = comp.reduce(sum, Algebra::MaxAbs, &[M]);
        comp.output(amax);
        let stages = CompositionFuser::new().fuse(comp, &[]);
        assert_eq!(stages.len(), 2);
        assert!(stages[0].problem.has_reduction());
        assert!(stages[1].problem.has_reduction());
    }

    #[test]
    fn splits_scalar_post_reduce_followed_by_full_space_max_abs() {
        let mut comp = ProblemComposition::new(Space::new(&[(M, 8), (K, 128)]));
        let x = comp.input(&[M, K]);
        let sum = comp.reduce(x, Algebra::Monoid(Monoid::Sum), &[K]);
        let mean = comp.map(MapOp::DivExtent { dim: K }, &[sum]);
        let amax = comp.reduce(mean, Algebra::MaxAbs, &[M]);
        comp.output(amax);
        let stages = CompositionFuser::new().fuse(comp, &[]);
        assert_eq!(stages.len(), 2);
        assert!(stages[0].problem.has_reduction());
        assert!(stages[1].problem.has_reduction());
    }

    #[test]
    fn fuses_two_pass_softmax_log_softmax_and_layer_norm_into_single_stage() {
        // Softmax: max -> sub -> exp -> sum -> div
        let mut sm = ProblemComposition::new(Space::new(&[(M, 8), (K, 128)]));
        let x = sm.input(&[M, K]);
        let row_max = sm.reduce(x, Algebra::Monoid(Monoid::Max), &[K]);
        let shifted = sm.map(MapOp::Sub, &[x, row_max]);
        let exp = sm.map(MapOp::Exp, &[shifted]);
        let denom = sm.reduce(exp, Algebra::Monoid(Monoid::Sum), &[K]);
        let probs = sm.map(MapOp::Div, &[exp, denom]);
        sm.output(probs);
        let sm_stages = CompositionFuser::new().fuse(sm, &[]);
        assert_eq!(sm_stages.len(), 1);
        assert!(sm_stages[0].problem.has_reduction());

        // Softmax + full-space MaxAbs -> single ClosedReduction stage
        let mut sm_amax = ProblemComposition::new(Space::new(&[(M, 8), (K, 128)]));
        let x = sm_amax.input(&[M, K]);
        let row_max = sm_amax.reduce(x, Algebra::Monoid(Monoid::Max), &[K]);
        let shifted = sm_amax.map(MapOp::Sub, &[x, row_max]);
        let exp = sm_amax.map(MapOp::Exp, &[shifted]);
        let denom = sm_amax.reduce(exp, Algebra::Monoid(Monoid::Sum), &[K]);
        let probs = sm_amax.map(MapOp::Div, &[exp, denom]);
        let amax = sm_amax.reduce(probs, Algebra::MaxAbs, &[M, K]);
        sm_amax.output(probs).output(amax);
        let sm_amax_stages = CompositionFuser::new().fuse(sm_amax, &[]);
        assert_eq!(sm_amax_stages.len(), 1);
        assert_eq!(sm_amax_stages[0].problem.outputs(), &[probs, amax]);

        // LogSoftmax: max -> sub -> exp -> sum -> log -> sub
        let mut lsm = ProblemComposition::new(Space::new(&[(M, 8), (K, 128)]));
        let x = lsm.input(&[M, K]);
        let row_max = lsm.reduce(x, Algebra::Monoid(Monoid::Max), &[K]);
        let shifted = lsm.map(MapOp::Sub, &[x, row_max]);
        let exp = lsm.map(MapOp::Exp, &[shifted]);
        let denom = lsm.reduce(exp, Algebra::Monoid(Monoid::Sum), &[K]);
        let log_denom = lsm.map(MapOp::Log, &[denom]);
        let out = lsm.map(MapOp::Sub, &[shifted, log_denom]);
        lsm.output(out);
        let lsm_stages = CompositionFuser::new().fuse(lsm, &[]);
        assert_eq!(lsm_stages.len(), 1);

        // LayerNorm: sum -> mean -> sub -> sq -> sum -> mean -> rsqrt_eps -> mul -> mul -> add
        let mut ln = ProblemComposition::new(Space::new(&[(M, 8), (K, 128)]));
        let x = ln.input(&[M, K]);
        let weight = ln.input(&[K]);
        let bias = ln.input(&[K]);
        let eps = ln.scalar();
        let sum = ln.reduce(x, Algebra::Monoid(Monoid::Sum), &[K]);
        let mean = ln.map(MapOp::DivExtent { dim: K }, &[sum]);
        let centered = ln.map(MapOp::Sub, &[x, mean]);
        let sq = ln.map(MapOp::Mul, &[centered, centered]);
        let var_sum = ln.reduce(sq, Algebra::Monoid(Monoid::Sum), &[K]);
        let var = ln.map(MapOp::DivExtent { dim: K }, &[var_sum]);
        let inv_std = ln.map(MapOp::RsqrtEps, &[var, eps]);
        let norm = ln.map(MapOp::Mul, &[centered, inv_std]);
        let scaled = ln.map(MapOp::Mul, &[norm, weight]);
        let out = ln.map(MapOp::Add, &[scaled, bias]);
        ln.output(out);
        let ln_stages = CompositionFuser::new().fuse(ln, &[]);
        assert_eq!(ln_stages.len(), 1);
    }

    #[test]
    fn splits_log_sum_exp_without_downstream_row_epilogue() {
        let mut lse = ProblemComposition::new(Space::new(&[(M, 8), (K, 128)]));
        let x = lse.input(&[M, K]);
        let row_max = lse.reduce(x, Algebra::Monoid(Monoid::Max), &[K]);
        let shifted = lse.map(MapOp::Sub, &[x, row_max]);
        let exp = lse.map(MapOp::Exp, &[shifted]);
        let denom = lse.reduce(exp, Algebra::Monoid(Monoid::Sum), &[K]);
        let log_denom = lse.map(MapOp::Log, &[denom]);
        let out = lse.map(MapOp::Add, &[row_max, log_denom]);
        lse.output(out);
        let stages = CompositionFuser::new().fuse(lse, &[]);
        assert_eq!(stages.len(), 2);
    }
}
