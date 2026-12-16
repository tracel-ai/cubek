//! Pass 1 rewrite: fuse adjacent `Map -> Map` nodes into a single `Map` expression tree.

use std::collections::HashMap;

use cubek_std::expr::ExprInput;

use crate::problem::{ProblemComposition, ProblemNode, ValueId};

/// Inline single-consumer non-output `Map` producers into downstream `Map` consumers.
pub fn fuse_maps<E: Clone>(composition: &ProblemComposition<E>) -> ProblemComposition<E> {
    let mut consumer_counts: HashMap<ValueId, usize> = HashMap::new();
    for node in &composition.nodes {
        for input in node.input_ids() {
            *consumer_counts.entry(input).or_insert(0) += 1;
        }
    }

    let mut map_producers: HashMap<ValueId, (Vec<ValueId>, cubek_std::expr::ExprTree)> =
        HashMap::new();
    for node in &composition.nodes {
        if let ProblemNode::Map { inputs, expr, out } = node {
            map_producers.insert(*out, (inputs.clone(), expr.clone()));
        }
    }

    let mut inlined = std::collections::HashSet::new();
    let mut rewritten_nodes = Vec::with_capacity(composition.nodes.len());

    for node in &composition.nodes {
        match node {
            ProblemNode::Map { inputs, expr, out } => {
                let mut new_inputs = inputs.clone();
                let mut new_expr = expr.clone();
                let mut changed = true;
                while changed {
                    changed = false;
                    for slot_idx in 0..new_inputs.len() {
                        let candidate = new_inputs[slot_idx];
                        let is_output = composition.value(candidate).is_output;
                        let single_use = consumer_counts.get(&candidate).copied().unwrap_or(0) == 1;
                        if !is_output
                            && single_use
                            && let Some((prod_inputs, prod_expr)) = map_producers.get(&candidate)
                        {
                            let offset = new_inputs.len() as u16;
                            new_expr = new_expr.inline_input(
                                ExprInput(slot_idx as u16),
                                prod_expr,
                                offset,
                            );
                            new_inputs.extend_from_slice(prod_inputs);
                            inlined.insert(candidate);
                            changed = true;
                            break;
                        }
                    }
                }
                rewritten_nodes.push(ProblemNode::Map {
                    inputs: new_inputs,
                    expr: new_expr,
                    out: *out,
                });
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

    ProblemComposition {
        space: composition.space.clone(),
        values: composition.values.clone(),
        nodes: rewritten_nodes,
        scalar_count: composition.scalar_count,
    }
}
