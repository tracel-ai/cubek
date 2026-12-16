//! Pass 1 rewrite: couple `Reduce(OnlineSoftmax, d)` feeding `Contract(SumProd, d, probs, V)`
//! into a single-pass `Reduce(OnlineSoftmaxProduct, d)` over the product monoid `(m, l, O)`.

use cubecl::tile::Semiring;
use cubek_std::expr::ReductionAlgebra;

use crate::problem::{NodeId, ProblemComposition, ProblemNode, ValueId};

/// A detected online-softmax contraction coupling over a shared reduced dimension.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CoupledOnlineSoftmax {
    pub softmax_node: NodeId,
    pub weight_map_node: NodeId,
    pub value_contract_node: NodeId,
    pub scores: ValueId,
    pub values: ValueId,
    pub output: ValueId,
}

/// Detect `Reduce(OnlineSoftmax, d, S) -> Map(exp(S - m) / l) -> Contract(SumProd, d, P, V)`
/// chains and rewrite them into a single-pass `OnlineSoftmaxProduct` reduction.
pub fn couple_online_softmax<E: Clone>(
    composition: &ProblemComposition<E>,
) -> (ProblemComposition<E>, Vec<CoupledOnlineSoftmax>) {
    let mut couplings = Vec::new();
    let mut remove = vec![false; composition.nodes.len()];
    let mut replacements: Vec<(usize, ProblemNode<E>)> = Vec::new();

    for (s_idx, s_node) in composition.nodes.iter().enumerate() {
        let ProblemNode::Reduce {
            algebra: ReductionAlgebra::OnlineSoftmax,
            dims: s_dims,
            input: scores,
            out: sm_out,
            ..
        } = s_node
        else {
            continue;
        };
        if s_dims.len() != 1 || composition.value(*sm_out).is_output {
            continue;
        }
        let shared_dim = s_dims[0];

        // Find Map(scores, sm_out -> probs)
        let Some((m_idx, probs)) = composition.nodes.iter().enumerate().find_map(|(i, n)| {
            if let ProblemNode::Map { inputs, out, .. } = n
                && inputs.contains(scores)
                && inputs.contains(sm_out)
                && !composition.value(*out).is_output
            {
                Some((i, *out))
            } else {
                None
            }
        }) else {
            continue;
        };

        // Find Contract(SumProd, [shared_dim], probs, V -> O)
        let Some((c_idx, values, final_out)) =
            composition.nodes.iter().enumerate().find_map(|(i, n)| {
                if let ProblemNode::Contract {
                    semiring: Semiring::SumProd,
                    dims,
                    lhs,
                    rhs,
                    out,
                } = n
                    && dims.as_slice() == [shared_dim]
                    && *lhs == probs
                {
                    Some((i, *rhs, *out))
                } else {
                    None
                }
            })
        else {
            continue;
        };

        remove[s_idx] = true;
        remove[m_idx] = true;
        replacements.push((
            c_idx,
            ProblemNode::Reduce {
                algebra: ReductionAlgebra::OnlineSoftmaxProduct,
                dims: vec![shared_dim],
                input: *scores,
                auxiliary: Some(values),
                out: final_out,
            },
        ));
        couplings.push(CoupledOnlineSoftmax {
            softmax_node: NodeId(s_idx as u16),
            weight_map_node: NodeId(m_idx as u16),
            value_contract_node: NodeId(c_idx as u16),
            scores: *scores,
            values,
            output: final_out,
        });
    }

    if couplings.is_empty() {
        return (composition.clone(), couplings);
    }

    let mut eliminated = std::collections::HashSet::new();
    for (i, &was_removed) in remove.iter().enumerate() {
        if was_removed {
            for out_id in composition.nodes[i].output_ids() {
                eliminated.insert(out_id);
            }
        }
    }

    let mut nodes = composition.nodes.clone();
    for (idx, replacement) in replacements {
        nodes[idx] = replacement;
    }
    let nodes: Vec<ProblemNode<E>> = nodes
        .into_iter()
        .enumerate()
        .filter(|(i, _)| !remove[*i])
        .map(|(_, n)| n)
        .collect();

    let mut remap = vec![ValueId(0); composition.values.len()];
    let mut values = Vec::with_capacity(composition.values.len());
    for (idx, spec) in composition.values.iter().enumerate() {
        let old = ValueId(idx as u16);
        if eliminated.contains(&old) && !spec.is_input && !spec.is_output {
            continue;
        }
        let new_id = ValueId(values.len() as u16);
        remap[idx] = new_id;
        values.push(spec.clone());
    }
    let nodes = nodes
        .into_iter()
        .map(|node| node.remap_values(&remap))
        .collect();

    (
        ProblemComposition {
            space: composition.space.clone(),
            values,
            nodes,
            scalar_count: composition.scalar_count,
        },
        couplings,
    )
}
