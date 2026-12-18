//! Deterministic Kahn topological ordering ([`TopologicalOrderer`]) shared by validation and
//! fusion.

use cubek_std::operand::NodeId;

use crate::problem::ProblemNode;

use super::id_map::IdMap;
use super::id_set::IdSet;

const INLINE_NODE_LIMIT: usize = 32;

/// Computes a deterministic topological order of [`ProblemNode`]s using Kahn's algorithm.
#[derive(Debug, Default)]
pub struct TopologicalOrderer {}

impl TopologicalOrderer {
    /// Creates an orderer instance.
    pub const fn new() -> Self {
        Self {}
    }

    /// Returns `true` if `nodes` contains no cycle under `producers` and every referenced producer
    /// is present in `nodes`.
    pub fn is_acyclic(&self, nodes: &[ProblemNode], producers: &IdMap<NodeId>) -> bool {
        if nodes.len() <= 1 {
            return nodes.first().is_none_or(|node| {
                !node
                    .inputs
                    .iter()
                    .any(|id| producers.contains_key(id.index()))
            });
        }
        if is_forward_ordered(nodes, producers) {
            return true;
        }
        if nodes.len() <= INLINE_NODE_LIMIT {
            return order_inline(nodes, producers).is_some();
        }
        order_heap(nodes, producers).is_some()
    }

    /// Returns `nodes` in deterministic topological order preserving input order among ready
    /// nodes, or unchanged when `nodes` contains a cycle.
    pub fn order_nodes(
        &self,
        nodes: Vec<ProblemNode>,
        producers: &IdMap<NodeId>,
    ) -> Vec<ProblemNode> {
        let len = nodes.len();
        if len <= 1 {
            return nodes;
        }
        if len <= INLINE_NODE_LIMIT {
            return match order_inline(&nodes, producers) {
                Some(order) => {
                    apply_if_changed(nodes, order[..len].iter().copied().map(usize::from))
                }
                None => nodes,
            };
        }
        match order_heap(&nodes, producers) {
            Some(order) => apply_if_changed(nodes, order.into_iter()),
            None => nodes,
        }
    }
}

fn find_node_pos(nodes: &[ProblemNode], id: NodeId) -> Option<usize> {
    let index = id.index();
    if nodes.get(index).is_some_and(|node| node.id == id) {
        return Some(index);
    }
    nodes.iter().position(|node| node.id == id)
}

fn is_forward_ordered(nodes: &[ProblemNode], producers: &IdMap<NodeId>) -> bool {
    for (pos, node) in nodes.iter().enumerate() {
        for &input in &node.inputs {
            let Some(&producer) = producers.get(input.index()) else {
                continue;
            };
            if !find_node_pos(nodes, producer).is_some_and(|p| p < pos) {
                return false;
            }
        }
    }
    true
}

fn order_inline(
    nodes: &[ProblemNode],
    producers: &IdMap<NodeId>,
) -> Option<[u8; INLINE_NODE_LIMIT]> {
    let len = nodes.len();
    let mut indegree = [0u32; INLINE_NODE_LIMIT];
    let mut dependents = [0u32; INLINE_NODE_LIMIT];
    for (pos, node) in nodes.iter().enumerate() {
        let bit = 1u32 << pos;
        for &input in &node.inputs {
            let Some(&producer) = producers.get(input.index()) else {
                continue;
            };
            let prod_pos = find_node_pos(nodes, producer)?;
            if dependents[prod_pos] & bit == 0 {
                dependents[prod_pos] |= bit;
                indegree[pos] += 1;
            }
        }
    }
    let mut queue = [0u8; INLINE_NODE_LIMIT];
    let mut tail = 0usize;
    for (pos, &deg) in indegree.iter().enumerate().take(len) {
        if deg == 0 {
            queue[tail] = pos as u8;
            tail += 1;
        }
    }
    let mut head = 0usize;
    while head < tail {
        let current = usize::from(queue[head]);
        head += 1;
        let mut mask = dependents[current];
        while mask != 0 {
            let child = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            indegree[child] -= 1;
            if indegree[child] == 0 {
                queue[tail] = child as u8;
                tail += 1;
            }
        }
    }
    (tail == len).then_some(queue)
}

fn order_heap(nodes: &[ProblemNode], producers: &IdMap<NodeId>) -> Option<Vec<usize>> {
    let len = nodes.len();
    let mut positions = IdMap::new();
    for (pos, node) in nodes.iter().enumerate() {
        positions.insert(node.id.index(), pos);
    }
    let mut indegree = vec![0usize; len];
    let mut dependents: Vec<Vec<usize>> = vec![Vec::new(); len];
    for (pos, node) in nodes.iter().enumerate() {
        let mut seen = IdSet::new();
        for &input in &node.inputs {
            let Some(&producer) = producers.get(input.index()) else {
                continue;
            };
            let prod_pos = *positions.get(producer.index())?;
            if seen.insert(prod_pos) {
                indegree[pos] += 1;
                dependents[prod_pos].push(pos);
            }
        }
    }
    let mut ordered: Vec<usize> = Vec::with_capacity(len);
    for (pos, &deg) in indegree.iter().enumerate() {
        if deg == 0 {
            ordered.push(pos);
        }
    }
    let mut head = 0usize;
    while head < ordered.len() {
        let current = ordered[head];
        head += 1;
        for &child in &dependents[current] {
            indegree[child] -= 1;
            if indegree[child] == 0 {
                ordered.push(child);
            }
        }
    }
    (ordered.len() == len).then_some(ordered)
}

fn apply_if_changed(
    nodes: Vec<ProblemNode>,
    order: impl Iterator<Item = usize> + Clone,
) -> Vec<ProblemNode> {
    if order.clone().enumerate().all(|(index, pos)| index == pos) {
        return nodes;
    }
    let mut slots: Vec<Option<ProblemNode>> = nodes.into_iter().map(Some).collect();
    order.filter_map(|pos| slots[pos].take()).collect()
}
