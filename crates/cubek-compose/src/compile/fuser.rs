//! Structural fusion pass ([`CompositionFuser`]) partitioning a validated [`ProblemComposition`]
//! into one or more [`StagePlan`]s strictly from DAG structure.

use std::collections::{HashMap, HashSet};

use cubek_std::algebra::Algebra;
use cubek_std::operand::{NodeId, OperandBindingSpec, OperandSpec, ProjectionKind, TensorId};
use cubek_std::routine::ScratchSpec;

use crate::problem::{ElementaryProblem, ProblemComposition, ProblemNode};

use super::dag::DagOrderer;
use super::{Pattern, StagePlan, StageProblem};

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
        let ordered = topological_nodes(composition.nodes);
        let groups = group_by_structure(ordered);
        build_stage_plans(
            &composition.space,
            &composition.operands,
            &composition.outputs,
            groups,
            bindings,
        )
    }
}

struct StageGroup {
    pattern: Pattern,
    nodes: Vec<ProblemNode>,
    has_online_softmax: bool,
}

fn topological_nodes(nodes: Vec<ProblemNode>) -> Vec<ProblemNode> {
    let mut producers: HashMap<TensorId, NodeId> = HashMap::new();
    for node in &nodes {
        for &output in &node.outputs {
            producers.insert(output, node.id);
        }
    }
    let Some(order) = DagOrderer::new().order(&nodes, &producers) else {
        return nodes;
    };
    let mut by_id: HashMap<NodeId, ProblemNode> =
        nodes.into_iter().map(|node| (node.id, node)).collect();
    order
        .into_iter()
        .filter_map(|id| by_id.remove(&id))
        .collect()
}

fn classify_node(problem: &ElementaryProblem) -> Pattern {
    match problem {
        ElementaryProblem::Map(_) => Pattern::Pointwise,
        ElementaryProblem::Reduce {
            algebra: Algebra::TopK,
            ..
        } => Pattern::RadixSelect,
        ElementaryProblem::Reduce { .. } => Pattern::RowReduction,
        ElementaryProblem::Contract { .. } => Pattern::Contraction,
        ElementaryProblem::Scan { .. } => Pattern::RecurrenceScan,
        ElementaryProblem::Scatter { .. } => Pattern::IndexedScatter,
        ElementaryProblem::DomainTransform(kind) => Pattern::DomainTransform(*kind),
    }
}

fn is_online_softmax(problem: &ElementaryProblem) -> bool {
    matches!(
        problem,
        ElementaryProblem::Reduce {
            algebra: Algebra::OnlineSoftmax,
            ..
        }
    )
}

fn group_by_structure(nodes: Vec<ProblemNode>) -> Vec<StageGroup> {
    let mut groups: Vec<StageGroup> = Vec::new();
    for node in nodes {
        let node_pattern = classify_node(&node.problem);
        let online = is_online_softmax(&node.problem);
        if let Some(current) = groups.last_mut()
            && let Some(merged) = try_merge_pattern(current, node_pattern, online)
        {
            current.pattern = merged;
            current.has_online_softmax |= online;
            current.nodes.push(node);
            continue;
        }
        groups.push(StageGroup {
            pattern: node_pattern,
            nodes: vec![node],
            has_online_softmax: online,
        });
    }
    groups
}

fn try_merge_pattern(
    current: &StageGroup,
    incoming: Pattern,
    incoming_online_softmax: bool,
) -> Option<Pattern> {
    match (current.pattern, incoming) {
        (Pattern::Pointwise, Pattern::Pointwise) => Some(Pattern::Pointwise),
        (Pattern::Pointwise, Pattern::RowReduction) => Some(Pattern::RowReduction),
        (Pattern::RowReduction, Pattern::Pointwise) => Some(Pattern::RowReduction),
        (Pattern::Contraction, Pattern::Pointwise) => Some(Pattern::Contraction),
        (Pattern::AttentionDiamond, Pattern::Pointwise) => Some(Pattern::AttentionDiamond),
        (Pattern::Contraction, Pattern::RowReduction)
            if incoming_online_softmax && !current.has_online_softmax =>
        {
            Some(Pattern::Contraction)
        }
        (Pattern::Contraction, Pattern::Contraction) if current.has_online_softmax => {
            Some(Pattern::AttentionDiamond)
        }
        _ => None,
    }
}

fn build_stage_plans(
    space: &cubecl::tile::Space,
    operands: &[OperandSpec],
    external_outputs: &[TensorId],
    groups: Vec<StageGroup>,
    bindings: &[OperandBindingSpec],
) -> Vec<StagePlan> {
    let external_set: HashSet<TensorId> = external_outputs.iter().copied().collect();
    let operand_map: HashMap<TensorId, &OperandSpec> =
        operands.iter().map(|spec| (spec.id, spec)).collect();
    let binding_map: HashMap<TensorId, &OperandBindingSpec> =
        bindings.iter().map(|spec| (spec.id, spec)).collect();
    let stage_count = groups.len();
    let consumers = collect_later_consumers(&groups);
    groups
        .into_iter()
        .enumerate()
        .map(|(stage_index, group)| {
            build_one_stage(
                space,
                group,
                stage_index,
                stage_count,
                &external_set,
                &consumers,
                &operand_map,
                &binding_map,
            )
        })
        .collect()
}

fn collect_later_consumers(groups: &[StageGroup]) -> Vec<HashSet<TensorId>> {
    let mut read_by_stage: Vec<HashSet<TensorId>> = groups
        .iter()
        .map(|group| {
            group
                .nodes
                .iter()
                .flat_map(|node| node.inputs.iter().copied())
                .collect()
        })
        .collect();
    for index in (0..read_by_stage.len().saturating_sub(1)).rev() {
        let later: Vec<TensorId> = read_by_stage[index + 1].iter().copied().collect();
        read_by_stage[index].extend(later);
    }
    read_by_stage
}

#[allow(clippy::too_many_arguments)]
fn build_one_stage(
    space: &cubecl::tile::Space,
    group: StageGroup,
    stage_index: usize,
    stage_count: usize,
    external_outputs: &HashSet<TensorId>,
    later_reads: &[HashSet<TensorId>],
    operands: &HashMap<TensorId, &OperandSpec>,
    bindings: &HashMap<TensorId, &OperandBindingSpec>,
) -> StagePlan {
    let produced: HashSet<TensorId> = group
        .nodes
        .iter()
        .flat_map(|node| node.outputs.iter().copied())
        .collect();
    let inputs = collect_stage_inputs(&group.nodes, &produced);
    let reads_after = (stage_index + 1 < stage_count).then(|| &later_reads[stage_index + 1]);
    let outputs = collect_stage_outputs(&group.nodes, external_outputs, reads_after);
    let scratch = collect_inter_stage_scratch(space, &outputs, external_outputs, operands);
    let stage_operands = collect_stage_operands(&group.nodes, &inputs, &outputs, operands);
    let stage_bindings = collect_stage_bindings(&inputs, &outputs, bindings);
    StagePlan {
        problem: StageProblem {
            space: space.clone(),
            operands: stage_operands,
            nodes: group.nodes,
            inputs,
            outputs,
            pattern: group.pattern,
        },
        scratch,
        bindings: stage_bindings,
        sink_contract: None,
    }
}

fn collect_stage_operands(
    nodes: &[ProblemNode],
    inputs: &[TensorId],
    outputs: &[TensorId],
    operands: &HashMap<TensorId, &OperandSpec>,
) -> Vec<OperandSpec> {
    let mut seen = HashSet::new();
    let mut queue: Vec<TensorId> = Vec::new();
    for &id in inputs.iter().chain(outputs.iter()) {
        if seen.insert(id) {
            queue.push(id);
        }
    }
    for node in nodes {
        for &id in node.inputs.iter().chain(node.outputs.iter()) {
            if seen.insert(id) {
                queue.push(id);
            }
        }
    }
    let mut collected = Vec::new();
    let mut index = 0usize;
    while index < queue.len() {
        let id = queue[index];
        index += 1;
        let Some(&spec) = operands.get(&id) else {
            continue;
        };
        if let Some(aux) = projection_auxiliary_id(&spec.projection)
            && seen.insert(aux)
        {
            queue.push(aux);
        }
        collected.push(spec.clone());
    }
    collected
}

fn projection_auxiliary_id(projection: &ProjectionKind) -> Option<TensorId> {
    match *projection {
        ProjectionKind::Shifted { offset_input } => Some(offset_input),
        ProjectionKind::Indexed { table_input } | ProjectionKind::Slabbed { table_input, .. } => {
            Some(table_input)
        }
        ProjectionKind::Paged {
            page_table_input, ..
        } => Some(page_table_input),
        ProjectionKind::Direct
        | ProjectionKind::Windowed { .. }
        | ProjectionKind::Resampled { .. } => None,
    }
}

fn collect_stage_inputs(nodes: &[ProblemNode], produced: &HashSet<TensorId>) -> Vec<TensorId> {
    let mut seen = HashSet::new();
    let mut inputs = Vec::new();
    for node in nodes {
        for &input in &node.inputs {
            if !produced.contains(&input) && seen.insert(input) {
                inputs.push(input);
            }
        }
    }
    inputs
}

fn collect_stage_outputs(
    nodes: &[ProblemNode],
    external_outputs: &HashSet<TensorId>,
    reads_after: Option<&HashSet<TensorId>>,
) -> Vec<TensorId> {
    let mut seen = HashSet::new();
    let mut outputs = Vec::new();
    for node in nodes {
        for &output in &node.outputs {
            let exported = external_outputs.contains(&output)
                || reads_after.is_some_and(|set| set.contains(&output));
            if exported && seen.insert(output) {
                outputs.push(output);
            }
        }
    }
    outputs
}

fn collect_inter_stage_scratch(
    space: &cubecl::tile::Space,
    outputs: &[TensorId],
    external_outputs: &HashSet<TensorId>,
    operands: &HashMap<TensorId, &OperandSpec>,
) -> Vec<ScratchSpec> {
    let mut scratch = Vec::new();
    for &output in outputs {
        if external_outputs.contains(&output) {
            continue;
        }
        let Some(spec) = operands.get(&output) else {
            continue;
        };
        if let Some(element_count) = static_element_count(space, &spec.dims) {
            scratch.push(ScratchSpec {
                elem: spec.storage_elem,
                element_count,
                alignment_bytes: spec.storage_elem.size().max(1),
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
    inputs: &[TensorId],
    outputs: &[TensorId],
    bindings: &HashMap<TensorId, &OperandBindingSpec>,
) -> Vec<OperandBindingSpec> {
    let mut seen = HashSet::new();
    let mut stage_bindings = Vec::new();
    for &id in inputs.iter().chain(outputs.iter()) {
        if seen.insert(id)
            && let Some(&spec) = bindings.get(&id)
        {
            stage_bindings.push(spec.clone());
        }
    }
    stage_bindings
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::quant::scheme::{QuantScheme, QuantStore, QuantValue};
    use cubecl::tile::{Dimension, Space};
    use cubek_std::algebra::Semiring;
    use cubek_std::layout::ColumnRoles;
    use cubek_std::operand::ProjectionKind;

    use crate::problem::MapOp;

    const M: Dimension = Dimension(0);
    const N: Dimension = Dimension(1);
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
    fn fuses_map_reduce_map_into_single_row_reduction_stage() {
        let comp = ProblemComposition {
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
                        algebra: Algebra::Add,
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
        };
        let stages = CompositionFuser::new().fuse(comp, &[]);
        assert_eq!(stages.len(), 1);
        assert_eq!(stages[0].problem.pattern, Pattern::RowReduction);
    }

    #[test]
    fn splits_two_contractions_into_two_stages() {
        let f32_elem = ElemType::Float(FloatKind::F32);
        let comp = ProblemComposition {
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
                        semiring: Semiring::AddMul,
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
                        semiring: Semiring::AddMul,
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
        };
        let stages = CompositionFuser::new().fuse(comp, &[]);
        assert_eq!(stages.len(), 2);
        assert_eq!(stages[0].problem.pattern, Pattern::Contraction);
        assert_eq!(stages[1].problem.pattern, Pattern::Contraction);
    }

    #[test]
    fn splits_reduce_contract_reduce_into_three_stages() {
        let f32_elem = ElemType::Float(FloatKind::F32);
        let comp = ProblemComposition {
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
                        algebra: Algebra::Max,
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
                        semiring: Semiring::AddMul,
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
                        algebra: Algebra::Add,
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
        };
        let stages = CompositionFuser::new().fuse(comp, &[]);
        assert_eq!(stages.len(), 3);
        assert_eq!(stages[0].problem.pattern, Pattern::RowReduction);
        assert_eq!(stages[1].problem.pattern, Pattern::Contraction);
        assert_eq!(stages[2].problem.pattern, Pattern::RowReduction);
    }

    #[test]
    fn matches_attention_diamond_structurally() {
        let f32_elem = ElemType::Float(FloatKind::F32);
        let comp = ProblemComposition {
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
                        semiring: Semiring::AddMul,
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
                        semiring: Semiring::AddMul,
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
        };
        let stages = CompositionFuser::new().fuse(comp, &[]);
        assert_eq!(stages.len(), 1);
        assert_eq!(stages[0].problem.pattern, Pattern::AttentionDiamond);
    }
}
