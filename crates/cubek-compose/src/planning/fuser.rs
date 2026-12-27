//! Structural fusion pass ([`CompositionFuser`]) partitioning a validated [`ProblemComposition`]
//! into one or more [`StagePlan`]s strictly from DAG structure.

use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::{Dimension, Space};
use cubek_std::algebra::Algebra;
use cubek_std::operand::{NodeId, OperandBindingSpec, OperandSpec, ProjectionKind, TensorId};
use cubek_std::routine::ScratchSpec;

use crate::problem::{DomainTransformKind, ElementaryProblem, ProblemComposition};

use super::id_map::IdMap;
use super::id_set::IdSet;
use super::topological::TopologicalOrderer;
use super::{ProblemNode, StagePlan, StageProblem};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StageShape {
    Pointwise,
    Reduction,
    Selection,
    Contraction,
    DualContraction,
    Scan,
    Scatter,
    DomainTransform(DomainTransformKind),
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
            let group = StageGroup {
                shape: classify_node(&parts.nodes[0].problem),
                nodes: parts.nodes,
                has_streaming_bridge: false,
                has_trailing_amax: false,
            };
            let external_set = id_set_from_tensors(&parts.outputs);
            return vec![build_single_stage(
                parts.space,
                group,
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

struct StageGroup {
    shape: StageShape,
    nodes: Vec<ProblemNode>,
    has_streaming_bridge: bool,
    has_trailing_amax: bool,
}

fn id_set_from_tensors(ids: &[TensorId]) -> IdSet {
    ids.iter().map(TensorId::index).collect()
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
    match problem {
        ElementaryProblem::Map(_) => StageShape::Pointwise,
        ElementaryProblem::Reduce {
            algebra: Algebra::TopK | Algebra::ArgTopK,
            ..
        } => StageShape::Selection,
        ElementaryProblem::Reduce { .. } => StageShape::Reduction,
        ElementaryProblem::Contract { .. } => StageShape::Contraction,
        ElementaryProblem::Scan { .. } => StageShape::Scan,
        ElementaryProblem::Scatter { .. } => StageShape::Scatter,
        ElementaryProblem::DomainTransform(kind) => StageShape::DomainTransform(*kind),
    }
}

fn is_streaming_bridge(problem: &ElementaryProblem) -> bool {
    matches!(
        problem,
        ElementaryProblem::Reduce { algebra, .. } if algebra.is_streaming_bridge()
    )
}

fn is_full_space_max_abs(node: &ProblemNode, operands: &[OperandSpec]) -> bool {
    let ElementaryProblem::Reduce {
        algebra: Algebra::MaxAbs,
        dims,
        runtime_k_input: None,
    } = &node.problem
    else {
        return false;
    };
    if dims.is_empty() || node.outputs.len() != 1 {
        return false;
    }
    find_spec(operands, node.outputs[0], |spec| spec.id).is_some_and(|spec| spec.dims.is_empty())
}

fn group_by_structure(nodes: Vec<ProblemNode>, operands: &[OperandSpec]) -> Vec<StageGroup> {
    let node_count = nodes.len();
    let mut groups: Vec<StageGroup> = Vec::with_capacity(1);
    for node in nodes {
        let node_shape = classify_node(&node.problem);
        let bridge = is_streaming_bridge(&node.problem);
        let full_max_abs = is_full_space_max_abs(&node, operands);
        if let Some(current) = groups.last_mut()
            && let Some(merged) = try_merge(current, node_shape, bridge, full_max_abs)
        {
            current.shape = merged;
            current.has_streaming_bridge |= bridge;
            current.has_trailing_amax |= full_max_abs;
            current.nodes.push(node);
            continue;
        }
        let mut stage_nodes = if groups.is_empty() {
            Vec::with_capacity(node_count)
        } else {
            Vec::with_capacity(1)
        };
        stage_nodes.push(node);
        groups.push(StageGroup {
            shape: node_shape,
            nodes: stage_nodes,
            has_streaming_bridge: bridge,
            has_trailing_amax: false,
        });
    }
    groups
}

fn try_merge(
    current: &StageGroup,
    incoming: StageShape,
    incoming_streaming_bridge: bool,
    incoming_full_space_max_abs: bool,
) -> Option<StageShape> {
    if current.has_trailing_amax {
        return None;
    }
    match (current.shape, incoming) {
        (StageShape::Pointwise, StageShape::Pointwise) => Some(StageShape::Pointwise),
        (StageShape::Pointwise, StageShape::Reduction) => Some(StageShape::Reduction),
        (StageShape::Reduction, StageShape::Pointwise) => Some(StageShape::Reduction),
        (StageShape::Contraction, StageShape::Pointwise) => Some(StageShape::Contraction),
        (StageShape::DualContraction, StageShape::Pointwise) => Some(StageShape::DualContraction),
        (StageShape::Contraction, StageShape::Reduction)
            if (incoming_streaming_bridge || incoming_full_space_max_abs)
                && !current.has_streaming_bridge =>
        {
            Some(StageShape::Contraction)
        }
        (StageShape::Contraction, StageShape::Contraction) if current.has_streaming_bridge => {
            Some(StageShape::DualContraction)
        }
        _ => None,
    }
}

fn build_stage_plans(
    space: Space,
    operands: Vec<OperandSpec>,
    external_outputs: &[TensorId],
    groups: Vec<StageGroup>,
    bindings: &[OperandBindingSpec],
    dynamic_dims: Vec<Dimension>,
) -> Vec<StagePlan> {
    let external_set = id_set_from_tensors(external_outputs);
    match <[StageGroup; 1]>::try_from(groups) {
        Ok([group]) => vec![build_single_stage(
            space,
            group,
            &external_set,
            operands,
            bindings,
            dynamic_dims,
        )],
        Err(groups) => {
            let consumers = collect_later_consumers(&groups, &operands);
            groups
                .into_iter()
                .enumerate()
                .map(|(stage_index, group)| {
                    build_one_stage(
                        space.clone(),
                        group,
                        stage_index,
                        &external_set,
                        &consumers,
                        &operands,
                        bindings,
                        dynamic_dims.clone(),
                    )
                })
                .collect()
        }
    }
}

fn build_single_stage(
    space: Space,
    group: StageGroup,
    external_outputs: &IdSet,
    mut operands: Vec<OperandSpec>,
    bindings: &[OperandBindingSpec],
    dynamic_dims: Vec<Dimension>,
) -> StagePlan {
    let produced: IdSet = group
        .nodes
        .iter()
        .flat_map(|node| node.outputs.iter().map(TensorId::index))
        .collect();
    let inputs = collect_stage_inputs(&group.nodes, &produced, &operands);
    let outputs = collect_stage_outputs(&group.nodes, external_outputs, None);
    retain_stage_operands(&group.nodes, &inputs, &outputs, &mut operands);
    let stage_bindings = collect_stage_bindings(&operands, bindings);
    StagePlan {
        problem: StageProblem::new(space, operands, group.nodes, inputs, outputs, dynamic_dims),
        scratch: Vec::new(),
        bindings: stage_bindings,
        sink_contract: None,
    }
}

fn retain_stage_operands(
    nodes: &[ProblemNode],
    inputs: &[TensorId],
    outputs: &[TensorId],
    operands: &mut Vec<OperandSpec>,
) {
    let mut used = IdSet::new();
    for &id in inputs.iter().chain(outputs.iter()) {
        used.insert(id.index());
    }
    for node in nodes {
        for &id in node.inputs.iter().chain(node.outputs.iter()) {
            used.insert(id.index());
        }
        if let Some(aux) = problem_auxiliary_id(&node.problem) {
            used.insert(aux.index());
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for spec in operands.iter() {
            if used.contains(spec.id.index())
                && let Some(aux) = projection_auxiliary_id(&spec.projection)
                && used.insert(aux.index())
            {
                changed = true;
            }
        }
    }
    operands.retain(|spec| used.contains(spec.id.index()));
}

fn collect_later_consumers(groups: &[StageGroup], operands: &[OperandSpec]) -> Vec<IdSet> {
    let mut read_by_stage: Vec<IdSet> = groups
        .iter()
        .map(|group| {
            let mut reads = IdSet::new();
            let mut touched = IdSet::new();
            for node in &group.nodes {
                for &input in &node.inputs {
                    reads.insert(input.index());
                    touched.insert(input.index());
                }
                for &output in &node.outputs {
                    touched.insert(output.index());
                }
                if let Some(aux) = problem_auxiliary_id(&node.problem) {
                    reads.insert(aux.index());
                    touched.insert(aux.index());
                }
            }
            let mut changed = true;
            while changed {
                changed = false;
                for spec in operands {
                    if touched.contains(spec.id.index())
                        && let Some(aux) = projection_auxiliary_id(&spec.projection)
                    {
                        reads.insert(aux.index());
                        if touched.insert(aux.index()) {
                            changed = true;
                        }
                    }
                }
            }
            reads
        })
        .collect();
    for index in (0..read_by_stage.len().saturating_sub(1)).rev() {
        let (head, tail) = read_by_stage.split_at_mut(index + 1);
        head[index].union_from(&tail[0]);
    }
    read_by_stage
}

#[allow(
    clippy::too_many_arguments,
    reason = "single-stage builder taking shared space, group, boundary sets, operands, bindings, and dynamic dims"
)]
fn build_one_stage(
    space: Space,
    group: StageGroup,
    stage_index: usize,
    external_outputs: &IdSet,
    later_reads: &[IdSet],
    operands: &[OperandSpec],
    bindings: &[OperandBindingSpec],
    dynamic_dims: Vec<Dimension>,
) -> StagePlan {
    let produced: IdSet = group
        .nodes
        .iter()
        .flat_map(|node| node.outputs.iter().map(TensorId::index))
        .collect();
    let inputs = collect_stage_inputs(&group.nodes, &produced, operands);
    let reads_after = later_reads.get(stage_index + 1);
    let outputs = collect_stage_outputs(&group.nodes, external_outputs, reads_after);
    let scratch = if reads_after.is_some() {
        collect_inter_stage_scratch(
            &space,
            &inputs,
            &outputs,
            external_outputs,
            operands,
            bindings,
        )
    } else {
        Vec::new()
    };
    let stage_operands = collect_stage_operands(&group.nodes, &inputs, &outputs, operands);
    let stage_bindings = collect_stage_bindings(&stage_operands, bindings);
    StagePlan {
        problem: StageProblem::new(
            space,
            stage_operands,
            group.nodes,
            inputs,
            outputs,
            dynamic_dims,
        ),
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
    let mut seen = IdSet::new();
    let mut queue: Vec<TensorId> = Vec::with_capacity(operands.len().min(32));
    for &id in inputs.iter().chain(outputs.iter()) {
        if seen.insert(id.index()) {
            queue.push(id);
        }
    }
    for node in nodes {
        for &id in node.inputs.iter().chain(node.outputs.iter()) {
            if seen.insert(id.index()) {
                queue.push(id);
            }
        }
        if let Some(aux) = problem_auxiliary_id(&node.problem)
            && seen.insert(aux.index())
        {
            queue.push(aux);
        }
    }
    let mut collected = Vec::with_capacity(queue.len());
    let mut index = 0usize;
    while index < queue.len() {
        let id = queue[index];
        index += 1;
        let Some(spec) = find_spec(operands, id, |spec| spec.id) else {
            continue;
        };
        if let Some(aux) = projection_auxiliary_id(&spec.projection)
            && seen.insert(aux.index())
        {
            queue.push(aux);
        }
        collected.push(spec.clone());
    }
    collected
}

fn problem_auxiliary_id(problem: &ElementaryProblem) -> Option<TensorId> {
    match problem {
        ElementaryProblem::Reduce {
            runtime_k_input: Some(id),
            ..
        }
        | ElementaryProblem::Scatter {
            index_input: id, ..
        } => Some(*id),
        ElementaryProblem::Map(crate::problem::MapOp::AttentionMask {
            window_input: Some(id),
            ..
        }) => Some(*id),
        _ => None,
    }
}

fn projection_auxiliary_id(projection: &ProjectionKind) -> Option<TensorId> {
    match *projection {
        ProjectionKind::Shifted { offset_input } => Some(offset_input),
        ProjectionKind::Indexed { table_input } | ProjectionKind::Slabbed { table_input, .. } => {
            Some(table_input)
        }
        ProjectionKind::RunDelimited { ends_input, .. } => Some(ends_input),
        ProjectionKind::Paged {
            page_table_input, ..
        } => Some(page_table_input),
        ProjectionKind::Direct
        | ProjectionKind::Windowed { .. }
        | ProjectionKind::Resampled { .. } => None,
    }
}

fn collect_stage_inputs(
    nodes: &[ProblemNode],
    produced: &IdSet,
    operands: &[OperandSpec],
) -> Vec<TensorId> {
    let mut seen = IdSet::new();
    let mut touched = IdSet::new();
    let mut inputs = Vec::new();
    for node in nodes {
        for &input in &node.inputs {
            let index = input.index();
            touched.insert(index);
            if !produced.contains(index) && seen.insert(index) {
                inputs.push(input);
            }
        }
        for &output in &node.outputs {
            touched.insert(output.index());
        }
        if let Some(aux) = problem_auxiliary_id(&node.problem) {
            let index = aux.index();
            touched.insert(index);
            if !produced.contains(index) && seen.insert(index) {
                inputs.push(aux);
            }
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for spec in operands {
            if touched.contains(spec.id.index())
                && let Some(aux) = projection_auxiliary_id(&spec.projection)
            {
                let index = aux.index();
                if touched.insert(index) {
                    changed = true;
                }
                if !produced.contains(index) && seen.insert(index) {
                    inputs.push(aux);
                }
            }
        }
    }
    inputs
}

fn collect_stage_outputs(
    nodes: &[ProblemNode],
    external_outputs: &IdSet,
    reads_after: Option<&IdSet>,
) -> Vec<TensorId> {
    let mut seen = IdSet::new();
    let mut outputs = Vec::new();
    for node in nodes {
        for &output in &node.outputs {
            let index = output.index();
            let exported = external_outputs.contains(index)
                || reads_after.is_some_and(|set| set.contains(index));
            if exported && seen.insert(index) {
                outputs.push(output);
            }
        }
    }
    outputs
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
    let mut scratch = Vec::new();
    for &output in outputs {
        if external_outputs.contains(output.index()) {
            continue;
        }
        let Some(spec) = find_spec(operands, output, |spec| spec.id) else {
            continue;
        };
        if let Some(element_count) = static_element_count(space, &spec.dims) {
            let elem = find_spec(bindings, output, |spec| spec.id)
                .map_or(fallback_elem, |spec| spec.storage_elem);
            scratch.push(ScratchSpec {
                elem,
                element_count,
                alignment_bytes: elem.size().max(1),
                zero_initialized: false,
                is_arrival_counter: false,
            });
        }
    }
    scratch
}

fn static_element_count(
    space: &cubecl::tile::Space,
    dims: &[cubecl::tile::Dimension],
) -> Option<usize> {
    let mut count = 1usize;
    for &dim in dims {
        if space.is_dynamic(dim) {
            return None;
        }
        count = count.saturating_mul(space.extent(dim));
    }
    Some(count)
}

fn collect_stage_bindings(
    stage_operands: &[OperandSpec],
    bindings: &[OperandBindingSpec],
) -> Vec<OperandBindingSpec> {
    let mut seen = IdSet::new();
    let mut stage_bindings = Vec::with_capacity(bindings.len().min(stage_operands.len()));
    for operand in stage_operands {
        if seen.insert(operand.id.index())
            && let Some(spec) = find_spec(bindings, operand.id, |spec| spec.id)
        {
            stage_bindings.push(*spec);
        }
    }
    stage_bindings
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
}
