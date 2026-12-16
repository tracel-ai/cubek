//! Pass 1 rewrite: fuse adjacent `Map -> Map` nodes into a single `Map` expression tree and
//! fold single-consumer `Map(square) -> Reduce(Sum)` into `Reduce(SumOfSquares)`, compacting
//! away eliminated intermediate values.

use std::collections::{HashMap, HashSet};

use cubecl::tile::Monoid;
use cubek_std::expr::{ExprInput, ExprTree, ReductionAlgebra};

use crate::problem::{ProblemComposition, ProblemNode, ValueId};

/// Inline single-consumer non-output `Map` producers into downstream `Map` consumers and fold
/// `Map(square) -> Reduce(Sum)` into `Reduce(SumOfSquares)`, removing eliminated intermediates.
pub fn fuse_maps<E: Clone>(composition: &ProblemComposition<E>) -> ProblemComposition<E> {
    let mut consumer_counts: HashMap<ValueId, usize> = HashMap::new();
    for node in &composition.nodes {
        for input in node.input_ids() {
            *consumer_counts.entry(input).or_insert(0) += 1;
        }
    }

    let mut map_producers: HashMap<ValueId, (Vec<ValueId>, ExprTree)> = HashMap::new();
    for node in &composition.nodes {
        if let ProblemNode::Map { inputs, expr, out } = node {
            map_producers.insert(*out, (inputs.clone(), expr.clone()));
        }
    }

    let square_expr = ExprTree::square();
    let mut inlined = HashSet::new();
    let mut rewritten_nodes = Vec::with_capacity(composition.nodes.len());

    for node in &composition.nodes {
        match node {
            ProblemNode::Map { inputs, expr, out } => {
                let mut new_inputs = inputs.clone();
                let mut new_expr = expr.clone();
                let mut removed_slots: HashSet<usize> = HashSet::new();
                let mut changed = true;
                while changed {
                    changed = false;
                    for slot_idx in 0..new_inputs.len() {
                        if removed_slots.contains(&slot_idx) {
                            continue;
                        }
                        let slot = ExprInput(slot_idx as u16);
                        if new_expr.restricts_input(slot) {
                            continue;
                        }
                        let candidate = new_inputs[slot_idx];
                        let is_output = composition.value(candidate).is_output;
                        let single_use = consumer_counts.get(&candidate).copied().unwrap_or(0) == 1;
                        if !is_output
                            && single_use
                            && let Some((prod_inputs, prod_expr)) = map_producers.get(&candidate)
                        {
                            let offset = new_inputs.len() as u16;
                            new_expr = new_expr.inline_input(slot, prod_expr, offset);
                            new_inputs.extend_from_slice(prod_inputs);
                            removed_slots.insert(slot_idx);
                            inlined.insert(candidate);
                            changed = true;
                            break;
                        }
                    }
                }
                if !removed_slots.is_empty() {
                    let mut table = vec![0u16; new_inputs.len()];
                    let mut compacted = Vec::with_capacity(new_inputs.len() - removed_slots.len());
                    for (idx, vid) in new_inputs.into_iter().enumerate() {
                        if removed_slots.contains(&idx) {
                            continue;
                        }
                        table[idx] = compacted.len() as u16;
                        compacted.push(vid);
                    }
                    new_inputs = compacted;
                    new_expr = new_expr.remap_inputs(&table);
                }
                rewritten_nodes.push(ProblemNode::Map {
                    inputs: new_inputs,
                    expr: new_expr,
                    out: *out,
                });
            }
            ProblemNode::Reduce {
                algebra: ReductionAlgebra::Scalar(Monoid::Sum),
                dims,
                input,
                auxiliary: None,
                out,
            } => {
                let is_output = composition.value(*input).is_output;
                let single_use = consumer_counts.get(input).copied().unwrap_or(0) == 1;
                if !is_output
                    && single_use
                    && let Some((prod_inputs, prod_expr)) = map_producers.get(input)
                    && *prod_expr == square_expr
                    && prod_inputs.len() == 1
                {
                    inlined.insert(*input);
                    rewritten_nodes.push(ProblemNode::Reduce {
                        algebra: ReductionAlgebra::SumOfSquares,
                        dims: dims.clone(),
                        input: prod_inputs[0],
                        auxiliary: None,
                        out: *out,
                    });
                } else {
                    rewritten_nodes.push(node.clone());
                }
            }
            other => rewritten_nodes.push(other.clone()),
        }
    }

    rewritten_nodes.retain(|node| {
        if let ProblemNode::Map { out, .. } = node {
            !inlined.contains(out)
        } else {
            true
        }
    });

    if inlined.is_empty() {
        return ProblemComposition {
            space: composition.space.clone(),
            values: composition.values.clone(),
            nodes: rewritten_nodes,
            scalar_count: composition.scalar_count,
        };
    }

    // Compact away eliminated non-input, non-output intermediates so ValueIds stay dense.
    let mut remap = vec![ValueId(0); composition.values.len()];
    let mut values = Vec::with_capacity(composition.values.len());
    for (idx, spec) in composition.values.iter().enumerate() {
        let old = ValueId(idx as u16);
        if inlined.contains(&old) && !spec.is_input && !spec.is_output {
            continue;
        }
        let new_id = ValueId(values.len() as u16);
        remap[idx] = new_id;
        values.push(spec.clone());
    }
    let nodes = rewritten_nodes
        .into_iter()
        .map(|node| node.remap_values(&remap))
        .collect();

    ProblemComposition {
        space: composition.space.clone(),
        values,
        nodes,
        scalar_count: composition.scalar_count,
    }
}
