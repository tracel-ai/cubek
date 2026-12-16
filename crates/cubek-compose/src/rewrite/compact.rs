//! Value-table compaction removing dead intermediates after an algebraic rewrite.

use crate::problem::{ProblemComposition, ProblemNode, ValueId};

/// Remove every `ValueId` not listed in `inlined` (preserving all inputs, outputs, and live
/// intermediates) and remap every `ProblemNode`, `inputs`, and `outputs` entry.
pub fn compact_composition<E: Clone>(
    problem: &ProblemComposition<E>,
    nodes: Vec<ProblemNode<E>>,
    dropped: &[ValueId],
) -> ProblemComposition<E> {
    let mut new_values = Vec::with_capacity(problem.values.len());
    let mut remap = vec![ValueId(0); problem.values.len()];

    for (idx, spec) in problem.values.iter().enumerate() {
        let old = ValueId(idx as u16);
        let keep = problem.is_input(old) || problem.is_output(old) || !dropped.contains(&old);
        if keep {
            let new_id = ValueId(new_values.len() as u16);
            remap[idx] = new_id;
            new_values.push(spec.clone());
        }
    }

    let remapped_nodes = nodes.iter().map(|node| node.remap_values(&remap)).collect();
    let inputs = problem
        .inputs
        .iter()
        .map(|&id| remap[usize::from(id.0)])
        .collect();
    let outputs = problem
        .outputs
        .iter()
        .map(|&id| remap[usize::from(id.0)])
        .collect();

    ProblemComposition {
        space: problem.space.clone(),
        values: new_values,
        inputs,
        outputs,
        nodes: remapped_nodes,
        scalar_count: problem.scalar_count,
    }
}

/// Count how many times each `ValueId` is consumed across all nodes of `problem`.
pub fn consumer_counts<E>(problem: &ProblemComposition<E>) -> Vec<usize> {
    let mut counts = vec![0usize; problem.values.len()];
    for node in &problem.nodes {
        for input in node.input_ids() {
            counts[usize::from(input.0)] += 1;
        }
    }
    counts
}
