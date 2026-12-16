//! Legal [`FusionCut`] enumeration partitioning a [`ProblemComposition`] into 1 or 2 launches.

use cubek_std::workspace::WorkspaceSpec;

use crate::plan::{CutChoice, ProblemFormats};
use crate::problem::{NodeId, ProblemComposition, ProblemNode, ValueId, ValueSpec};

/// One valid partition of a [`ProblemComposition`] into one or two sequential GPU launches.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FusionCut<E = ()> {
    /// Structural cut choice identifying this partition.
    pub choice: CutChoice,
    /// Ordered stage compositions executed sequentially (Position Usage and Arrival Usage).
    pub launches: Vec<ProblemComposition<E>>,
    /// For each launch, maps stage-local `ValueId` back to the parent composition's `ValueId`
    /// (Position Usage).
    pub value_maps: Vec<Vec<ValueId>>,
    /// Parent `ValueId`s allocated as temporary scratch buffers between stages (Arrival Usage).
    pub scratch_values: Vec<ValueId>,
    /// Workspace required to hold `scratch_values`.
    pub workspace: WorkspaceSpec,
}

/// Enumerates valid fusion cuts for a validated [`ProblemComposition`].
pub struct CutEnumerator;

impl CutEnumerator {
    /// Enumerate the single-launch fused cut plus valid two-launch cuts before non-initial
    /// `Contract` or `Reduce` boundaries.
    pub fn enumerate<E: Clone>(
        problem: &ProblemComposition<E>,
        formats: &ProblemFormats,
    ) -> Vec<FusionCut<E>> {
        let mut cuts = vec![single_launch_cut(problem)];
        if problem.nodes.len() <= 1 {
            return cuts;
        }
        for split in 1..problem.nodes.len() {
            if !is_cut_boundary(&problem.nodes[split]) {
                continue;
            }
            if let Some(cut) = split_at(problem, formats, split) {
                cuts.push(cut);
            }
        }
        cuts
    }

    /// Resolve a specific [`CutChoice`] on `problem`, if valid.
    pub fn resolve<E: Clone>(
        problem: &ProblemComposition<E>,
        formats: &ProblemFormats,
        choice: CutChoice,
    ) -> Option<FusionCut<E>> {
        match choice {
            CutChoice::SingleLaunch => Some(single_launch_cut(problem)),
            CutChoice::SplitBefore(NodeId(idx)) => split_at(problem, formats, usize::from(idx)),
        }
    }
}

fn single_launch_cut<E: Clone>(problem: &ProblemComposition<E>) -> FusionCut<E> {
    let identity_map: Vec<ValueId> = (0..problem.values.len())
        .map(|i| ValueId(i as u16))
        .collect();
    FusionCut {
        choice: CutChoice::SingleLaunch,
        launches: vec![problem.clone()],
        value_maps: vec![identity_map],
        scratch_values: Vec::new(),
        workspace: WorkspaceSpec::default(),
    }
}

fn is_cut_boundary<E>(node: &ProblemNode<E>) -> bool {
    matches!(node, ProblemNode::Contract { .. } | ProblemNode::Reduce { .. })
}

fn split_at<E: Clone>(
    problem: &ProblemComposition<E>,
    formats: &ProblemFormats,
    split: usize,
) -> Option<FusionCut<E>> {
    if split == 0 || split >= problem.nodes.len() {
        return None;
    }
    let first_nodes = &problem.nodes[..split];
    let second_nodes = &problem.nodes[split..];

    let produced_in_first = produced_flags(problem.values.len(), first_nodes);
    let crossing = crossing_values(problem, second_nodes, &produced_in_first);
    if crossing.is_empty() {
        return None;
    }

    let (first, first_map) = compact_stage(problem, first_nodes, &[], &crossing)?;
    let (second, second_map) = compact_stage(problem, second_nodes, &crossing, &[])?;

    let scratch_values: Vec<ValueId> = crossing
        .iter()
        .copied()
        .filter(|&vid| !problem.is_output(vid))
        .collect();
    let scratch_bytes: usize = scratch_values
        .iter()
        .map(|&vid| problem.value(vid).byte_count(&problem.space, formats.elem_for_value(problem, vid)))
        .sum();

    Some(FusionCut {
        choice: CutChoice::SplitBefore(NodeId(split as u16)),
        launches: vec![first, second],
        value_maps: vec![first_map, second_map],
        scratch_values,
        workspace: WorkspaceSpec {
            scratch_bytes: scratch_bytes as u64,
            arrival_counter_count: 0,
        },
    })
}

fn produced_flags<E>(value_count: usize, nodes: &[ProblemNode<E>]) -> Vec<bool> {
    let mut produced = vec![false; value_count];
    for node in nodes {
        for &out in node.output_ids() {
            produced[usize::from(out.0)] = true;
        }
    }
    produced
}

fn crossing_values<E>(
    problem: &ProblemComposition<E>,
    second_nodes: &[ProblemNode<E>],
    produced_in_first: &[bool],
) -> Vec<ValueId> {
    let mut crossing = Vec::new();
    for node in second_nodes {
        for input in node.input_ids() {
            let crosses = produced_in_first[usize::from(input.0)]
                && !problem.is_input(input)
                && !crossing.contains(&input);
            if crosses {
                crossing.push(input);
            }
        }
    }
    crossing
}

fn compact_stage<E: Clone>(
    parent: &ProblemComposition<E>,
    nodes: &[ProblemNode<E>],
    extra_inputs: &[ValueId],
    extra_outputs: &[ValueId],
) -> Option<(ProblemComposition<E>, Vec<ValueId>)> {
    let mut referenced = vec![false; parent.values.len()];
    let mut produced = vec![false; parent.values.len()];
    for node in nodes {
        for input in node.input_ids() {
            referenced[usize::from(input.0)] = true;
        }
        for &out in node.output_ids() {
            referenced[usize::from(out.0)] = true;
            produced[usize::from(out.0)] = true;
        }
    }

    let mut local_values: Vec<ValueSpec> = Vec::new();
    let mut local_inputs: Vec<ValueId> = Vec::new();
    let mut local_outputs: Vec<ValueId> = Vec::new();
    let mut parent_to_local = vec![ValueId(0); parent.values.len()];
    let mut local_to_parent: Vec<ValueId> = Vec::new();

    for (idx, spec) in parent.values.iter().enumerate() {
        if !referenced[idx] {
            continue;
        }
        let parent_id = ValueId(idx as u16);
        let local_id = ValueId(local_values.len() as u16);
        parent_to_local[idx] = local_id;
        local_to_parent.push(parent_id);
        local_values.push(spec.clone());

        let is_in = parent.is_input(parent_id) || extra_inputs.contains(&parent_id);
        let is_out =
            (parent.is_output(parent_id) && produced[idx]) || extra_outputs.contains(&parent_id);
        if is_in {
            local_inputs.push(local_id);
        }
        if is_out {
            local_outputs.push(local_id);
        }
    }

    let local_nodes = nodes
        .iter()
        .map(|node| node.remap_values(&parent_to_local))
        .collect();
    let stage = ProblemComposition {
        space: parent.space.clone(),
        values: local_values,
        inputs: local_inputs,
        outputs: local_outputs,
        nodes: local_nodes,
        scalar_count: parent.scalar_count,
    };
    stage.validate().ok()?;
    Some((stage, local_to_parent))
}

#[cfg(test)]
mod tests {
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::{Dimension, Monoid, Semiring, Space};

    use super::*;

    const M: Dimension = Dimension(0);
    const N: Dimension = Dimension(1);
    const K: Dimension = Dimension(2);
    const F32: ElemType = ElemType::Float(FloatKind::F32);

    #[test]
    fn single_node_has_only_single_launch_cut() {
        let mut pc = ProblemComposition::<()>::builder(Space::new(&[(M, 8), (K, 16)]));
        let x = pc.input(&[M, K]);
        let out = pc.reduce(Monoid::Sum, &[K], x);
        pc.output(out);
        let comp = pc.build().expect("valid");
        let formats = ProblemFormats::uniform(1, 1, F32);
        let cuts = CutEnumerator::enumerate(&comp, &formats);
        assert_eq!(cuts.len(), 1);
        assert_eq!(cuts[0].choice, CutChoice::SingleLaunch);
    }

    #[test]
    fn matmul_then_reduce_offers_fused_and_split_cuts() {
        let mut pc = ProblemComposition::<()>::builder(Space::new(&[(M, 4), (N, 8), (K, 8)]));
        let a = pc.input(&[M, K]);
        let w = pc.input(&[K, N]);
        let mm = pc.contract(Semiring::SumProd, &[K], a, w);
        let sum = pc.reduce(Monoid::Sum, &[N], mm);
        pc.output(sum);
        let comp = pc.build().expect("valid");

        let formats = ProblemFormats::uniform(2, 1, F32);
        let cuts = CutEnumerator::enumerate(&comp, &formats);
        assert_eq!(cuts.len(), 2);
        assert_eq!(cuts[1].choice, CutChoice::SplitBefore(NodeId(1)));
        assert_eq!(cuts[1].workspace.scratch_bytes, 4 * 8 * 4);
    }

    #[test]
    fn split_does_not_charge_scratch_for_caller_output_crossing() {
        let mut pc = ProblemComposition::<()>::builder(Space::new(&[(M, 4), (K, 8)]));
        let x = pc.input(&[M, K]);
        let y = pc.map(&[x], |e, [x]| e.mul(x, x));
        let sum = pc.reduce(Monoid::Sum, &[K], y);
        pc.outputs(&[y, sum]);
        let comp = pc.build().expect("valid");

        let formats = ProblemFormats::uniform(1, 2, F32);
        let cuts = CutEnumerator::enumerate(&comp, &formats);
        assert_eq!(cuts.len(), 2);
        assert_eq!(cuts[1].workspace.scratch_bytes, 0);
    }
}
