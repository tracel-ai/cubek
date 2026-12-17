//! Deterministic Kahn topological ordering ([`DagOrderer`]) shared by validation and fusion.

use std::collections::{HashMap, HashSet, VecDeque};

use cubek_std::operand::{NodeId, TensorId};

use crate::problem::ProblemNode;

/// Computes a deterministic topological order of [`ProblemNode`]s using Kahn's algorithm.
#[derive(Debug, Default)]
pub struct DagOrderer {}

impl DagOrderer {
    /// Creates an orderer instance.
    pub const fn new() -> Self {
        Self {}
    }

    /// Returns node identifiers in topological order preserving input order among ready nodes, or
    /// `None` if `nodes` contains a cycle.
    pub fn order(
        &self,
        nodes: &[ProblemNode],
        producers: &HashMap<TensorId, NodeId>,
    ) -> Option<Vec<NodeId>> {
        let mut indegree: HashMap<NodeId, usize> =
            nodes.iter().map(|node| (node.id, 0usize)).collect();
        let mut dependents: HashMap<NodeId, Vec<NodeId>> = HashMap::new();
        for node in nodes {
            record_node_edges(node, producers, &mut indegree, &mut dependents);
        }
        let mut ready: VecDeque<NodeId> = nodes
            .iter()
            .map(|node| node.id)
            .filter(|id| indegree.get(id).copied().unwrap_or(0) == 0)
            .collect();
        let mut ordered = Vec::with_capacity(nodes.len());
        while let Some(current) = ready.pop_front() {
            ordered.push(current);
            release_dependents(current, &dependents, &mut indegree, &mut ready);
        }
        (ordered.len() == nodes.len()).then_some(ordered)
    }
}

fn record_node_edges(
    node: &ProblemNode,
    producers: &HashMap<TensorId, NodeId>,
    indegree: &mut HashMap<NodeId, usize>,
    dependents: &mut HashMap<NodeId, Vec<NodeId>>,
) {
    let mut seen_deps = HashSet::new();
    for &input in &node.inputs {
        let Some(&producer) = producers.get(&input) else {
            continue;
        };
        if seen_deps.insert(producer) {
            *indegree.entry(node.id).or_insert(0) += 1;
            dependents.entry(producer).or_default().push(node.id);
        }
    }
}

fn release_dependents(
    current: NodeId,
    dependents: &HashMap<NodeId, Vec<NodeId>>,
    indegree: &mut HashMap<NodeId, usize>,
    ready: &mut VecDeque<NodeId>,
) {
    let Some(children) = dependents.get(&current) else {
        return;
    };
    for &child in children {
        let entry = indegree.entry(child).or_insert(0);
        *entry -= 1;
        if *entry == 0 {
            ready.push_back(child);
        }
    }
}
