//! Pass 1 rewrite: detect Single-Signal Multiple-Weights `Contract` pairs sharing an input and
//! reduced dimensions (e.g. `x · W_gate` and `x · W_up`, or `Q/K/V` projections).

use cubecl::tile::Dimension;

use crate::problem::{NodeId, ProblemComposition, ProblemNode, ValueId};

/// Named constant dimension representing a stacked role axis introduced by shared-input pairing.
pub const PAIRED_ROLE: Dimension = Dimension(250);

/// A detected pair (or group) of `Contract` nodes sharing `signal` and `reduced_dims`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SharedInputGroup {
    pub signal: ValueId,
    pub reduced_dims: Vec<Dimension>,
    pub contract_nodes: Vec<NodeId>,
    pub weights: Vec<ValueId>,
    pub outputs: Vec<ValueId>,
}

/// Find every group of 2+ `Contract` nodes that share the same `lhs` (or `rhs`), `semiring`,
/// `dims`, and output dimensions.
pub fn find_shared_input_groups<E>(composition: &ProblemComposition<E>) -> Vec<SharedInputGroup> {
    let mut visited = vec![false; composition.nodes.len()];
    let mut groups = Vec::new();

    for i in 0..composition.nodes.len() {
        if visited[i] {
            continue;
        }
        let ProblemNode::Contract {
            semiring,
            dims,
            lhs,
            rhs,
            out,
        } = &composition.nodes[i]
        else {
            continue;
        };
        let out_dims = &composition.value(*out).dimensions;
        let out_elem = composition.value(*out).elem;
        let mut contract_nodes = vec![NodeId(i as u16)];
        let mut weights = vec![*rhs];
        let mut outputs = vec![*out];

        for j in (i + 1)..composition.nodes.len() {
            if visited[j] {
                continue;
            }
            if let ProblemNode::Contract {
                semiring: s2,
                dims: d2,
                lhs: l2,
                rhs: r2,
                out: o2,
            } = &composition.nodes[j]
                && s2 == semiring
                && d2 == dims
                && l2 == lhs
                && &composition.value(*o2).dimensions == out_dims
                && composition.value(*o2).elem == out_elem
            {
                visited[j] = true;
                contract_nodes.push(NodeId(j as u16));
                weights.push(*r2);
                outputs.push(*o2);
            }
        }

        if contract_nodes.len() >= 2 {
            visited[i] = true;
            groups.push(SharedInputGroup {
                signal: *lhs,
                reduced_dims: dims.clone(),
                contract_nodes,
                weights,
                outputs,
            });
        }
    }

    groups
}
