//! Structural fusion pass ([`CompositionFuser`]) partitioning a validated [`ProblemComposition`]
//! into one or more [`StagePlan`]s strictly from DAG structure.

use cubecl::tile::Space;
use cubek_std::algebra::Algebra;
use cubek_std::operand::{NodeId, OperandBindingSpec, OperandSpec, ProjectionKind, TensorId};
use cubek_std::routine::ScratchSpec;

use crate::problem::{ElementaryProblem, ProblemComposition, ProblemNode};

use super::dag::DagOrderer;
use super::id_map::IdMap;
use super::id_set::IdSet;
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
        if composition.nodes.len() == 1 {
            let group = StageGroup {
                pattern: classify_node(&composition.nodes[0].problem),
                nodes: composition.nodes,
                has_online_softmax: false,
            };
            let external_set = id_set_from_tensors(&composition.outputs);
            return vec![build_one_stage(
                composition.space,
                group,
                0,
                &external_set,
                &[],
                &composition.operands,
                bindings,
            )];
        }
        let ordered = topological_nodes(composition.nodes);
        let groups = group_by_structure(ordered);
        build_stage_plans(
            composition.space,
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
    DagOrderer::new().reorder_nodes(nodes, &producers)
}

fn classify_node(problem: &ElementaryProblem) -> Pattern {
    match problem {
        ElementaryProblem::Map(_) => Pattern::Pointwise,
        ElementaryProblem::Reduce {
            algebra: Algebra::TopK | Algebra::ArgTopK,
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
    let node_count = nodes.len();
    let mut groups: Vec<StageGroup> = Vec::with_capacity(1);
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
        let mut stage_nodes = if groups.is_empty() {
            Vec::with_capacity(node_count)
        } else {
            Vec::with_capacity(1)
        };
        stage_nodes.push(node);
        groups.push(StageGroup {
            pattern: node_pattern,
            nodes: stage_nodes,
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
    space: Space,
    operands: &[OperandSpec],
    external_outputs: &[TensorId],
    groups: Vec<StageGroup>,
    bindings: &[OperandBindingSpec],
) -> Vec<StagePlan> {
    let external_set = id_set_from_tensors(external_outputs);
    match <[StageGroup; 1]>::try_from(groups) {
        Ok([group]) => vec![build_one_stage(
            space,
            group,
            0,
            &external_set,
            &[],
            operands,
            bindings,
        )],
        Err(groups) => {
            let consumers = collect_later_consumers(&groups);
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
                        operands,
                        bindings,
                    )
                })
                .collect()
        }
    }
}

fn collect_later_consumers(groups: &[StageGroup]) -> Vec<IdSet> {
    let mut read_by_stage: Vec<IdSet> = groups
        .iter()
        .map(|group| {
            group
                .nodes
                .iter()
                .flat_map(|node| node.inputs.iter().map(TensorId::index))
                .collect()
        })
        .collect();
    for index in (0..read_by_stage.len().saturating_sub(1)).rev() {
        let (head, tail) = read_by_stage.split_at_mut(index + 1);
        head[index].union_from(&tail[0]);
    }
    read_by_stage
}

fn build_one_stage(
    space: Space,
    group: StageGroup,
    stage_index: usize,
    external_outputs: &IdSet,
    later_reads: &[IdSet],
    operands: &[OperandSpec],
    bindings: &[OperandBindingSpec],
) -> StagePlan {
    let produced: IdSet = group
        .nodes
        .iter()
        .flat_map(|node| node.outputs.iter().map(TensorId::index))
        .collect();
    let inputs = collect_stage_inputs(&group.nodes, &produced);
    let reads_after = later_reads.get(stage_index + 1);
    let outputs = collect_stage_outputs(&group.nodes, external_outputs, reads_after);
    let scratch = if reads_after.is_some() {
        collect_inter_stage_scratch(&space, &outputs, external_outputs, operands)
    } else {
        Vec::new()
    };
    let stage_operands = collect_stage_operands(&group.nodes, &inputs, &outputs, operands);
    let stage_bindings = collect_stage_bindings(&inputs, &outputs, bindings);
    StagePlan {
        problem: StageProblem {
            space,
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

fn collect_stage_inputs(nodes: &[ProblemNode], produced: &IdSet) -> Vec<TensorId> {
    let mut seen = IdSet::new();
    let mut inputs = Vec::new();
    for node in nodes {
        for &input in &node.inputs {
            let index = input.index();
            if !produced.contains(index) && seen.insert(index) {
                inputs.push(input);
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
    outputs: &[TensorId],
    external_outputs: &IdSet,
    operands: &[OperandSpec],
) -> Vec<ScratchSpec> {
    let mut scratch = Vec::new();
    for &output in outputs {
        if external_outputs.contains(output.index()) {
            continue;
        }
        let Some(spec) = find_spec(operands, output, |spec| spec.id) else {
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
    bindings: &[OperandBindingSpec],
) -> Vec<OperandBindingSpec> {
    let mut seen = IdSet::new();
    let mut stage_bindings = Vec::with_capacity(bindings.len().min(inputs.len() + outputs.len()));
    for &id in inputs.iter().chain(outputs.iter()) {
        if seen.insert(id.index())
            && let Some(spec) = find_spec(bindings, id, |spec| spec.id)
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

    #[test]
    fn single_node_fast_path_filters_unused_operands_and_deduplicates_inputs() {
        let comp = ProblemComposition {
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
        };
        let stages = CompositionFuser::new().fuse(comp, &[]);
        assert_eq!(stages.len(), 1);
        assert_eq!(stages[0].problem.inputs, vec![TensorId::new(70)]);
        assert_eq!(stages[0].problem.outputs, vec![TensorId::new(80)]);
        let operand_ids: Vec<TensorId> = stages[0].problem.operands.iter().map(|o| o.id).collect();
        assert_eq!(operand_ids, vec![TensorId::new(70), TensorId::new(80)]);
        assert!(stages[0].scratch.is_empty());
    }

    #[test]
    fn preserves_kahn_order_for_out_of_order_and_large_graphs() {
        // Out-of-order: [0, 1(dep 0), 2] -> Kahn order [0, 2, 1].
        let comp = ProblemComposition {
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
        };
        let stages = CompositionFuser::new().fuse(comp, &[]);
        let ids: Vec<NodeId> = stages[0].problem.nodes.iter().map(|n| n.id).collect();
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
        let large = ProblemComposition {
            space: Space::new(&[(M, 4)]),
            operands,
            nodes,
            inputs: vec![TensorId::new(50)],
            outputs: vec![TensorId::new(count + 50)],
            dynamic_dims: vec![],
        };
        let stages = CompositionFuser::new().fuse(large, &[]);
        let ids: Vec<u16> = stages[0]
            .problem
            .nodes
            .iter()
            .map(|n| n.id.index() as u16)
            .collect();
        assert_eq!(ids, (100..100 + count).collect::<Vec<_>>());
    }
}
