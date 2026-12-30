//! Deterministic Kahn topological ordering ([`TopologicalOrderer`]) shared by validation and
//! fusion.

use cubek_std::operand::NodeId;

use super::ProblemNode;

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
            let Some(order) = order_inline(&nodes, producers) else {
                return nodes;
            };
            return apply_if_changed(nodes, order[..len].iter().copied().map(usize::from));
        }
        let Some(order) = order_heap(&nodes, producers) else {
            return nodes;
        };
        apply_if_changed(nodes, order.into_iter())
    }
}

fn find_node_pos(nodes: &[ProblemNode], id: NodeId) -> Option<usize> {
    let index = id.index();
    if nodes.get(index).is_some_and(|node| node.id == id) {
        return Some(index);
    }
    nodes.iter().position(|node| node.id == id)
}

fn node_inputs_precede(
    nodes: &[ProblemNode],
    pos: usize,
    node: &ProblemNode,
    producers: &IdMap<NodeId>,
) -> bool {
    node.inputs.iter().all(|input| {
        producers
            .get(input.index())
            .is_none_or(|&prod| find_node_pos(nodes, prod).is_some_and(|p| p < pos))
    })
}

fn is_forward_ordered(nodes: &[ProblemNode], producers: &IdMap<NodeId>) -> bool {
    nodes
        .iter()
        .enumerate()
        .all(|(pos, node)| node_inputs_precede(nodes, pos, node, producers))
}

fn add_inline_edges(
    nodes: &[ProblemNode],
    pos: usize,
    node: &ProblemNode,
    producers: &IdMap<NodeId>,
    indegree: &mut [u32; INLINE_NODE_LIMIT],
    dependents: &mut [u32; INLINE_NODE_LIMIT],
) -> Option<()> {
    let bit = 1u32 << pos;
    for &input in &node.inputs {
        let Some(&producer) = producers.get(input.index()) else {
            continue;
        };
        let prod_pos = find_node_pos(nodes, producer)?;
        let is_new = dependents[prod_pos] & bit == 0;
        dependents[prod_pos] |= bit;
        indegree[pos] += u32::from(is_new);
    }
    Some(())
}

fn release_inline_dependents(
    mut mask: u32,
    indegree: &mut [u32; INLINE_NODE_LIMIT],
    queue: &mut [u8; INLINE_NODE_LIMIT],
    tail: &mut usize,
) {
    while mask != 0 {
        let child = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        indegree[child] -= 1;
        if indegree[child] != 0 {
            continue;
        }
        queue[*tail] = child as u8;
        *tail += 1;
    }
}

fn order_inline(
    nodes: &[ProblemNode],
    producers: &IdMap<NodeId>,
) -> Option<[u8; INLINE_NODE_LIMIT]> {
    let len = nodes.len();
    let mut indegree = [0u32; INLINE_NODE_LIMIT];
    let mut dependents = [0u32; INLINE_NODE_LIMIT];
    for (pos, node) in nodes.iter().enumerate() {
        add_inline_edges(nodes, pos, node, producers, &mut indegree, &mut dependents)?;
    }
    let mut queue = [0u8; INLINE_NODE_LIMIT];
    let mut tail = 0usize;
    for (pos, &deg) in indegree.iter().enumerate().take(len) {
        if deg != 0 {
            continue;
        }
        queue[tail] = pos as u8;
        tail += 1;
    }
    let mut head = 0usize;
    while head < tail {
        let current = usize::from(queue[head]);
        head += 1;
        release_inline_dependents(dependents[current], &mut indegree, &mut queue, &mut tail);
    }
    (tail == len).then_some(queue)
}

fn add_heap_edges(
    pos: usize,
    node: &ProblemNode,
    producers: &IdMap<NodeId>,
    positions: &IdMap<usize>,
    indegree: &mut [usize],
    dependents: &mut [Vec<usize>],
) -> Option<()> {
    let mut seen = IdSet::new();
    for &input in &node.inputs {
        let Some(&producer) = producers.get(input.index()) else {
            continue;
        };
        let prod_pos = *positions.get(producer.index())?;
        if !seen.insert(prod_pos) {
            continue;
        }
        indegree[pos] += 1;
        dependents[prod_pos].push(pos);
    }
    Some(())
}

fn release_heap_dependents(children: &[usize], indegree: &mut [usize], ordered: &mut Vec<usize>) {
    for &child in children {
        indegree[child] -= 1;
        if indegree[child] != 0 {
            continue;
        }
        ordered.push(child);
    }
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
        add_heap_edges(
            pos,
            node,
            producers,
            &positions,
            &mut indegree,
            &mut dependents,
        )?;
    }
    let mut ordered: Vec<usize> = indegree
        .iter()
        .enumerate()
        .filter_map(|(pos, &deg)| (deg == 0).then_some(pos))
        .collect();
    let mut head = 0usize;
    while head < ordered.len() {
        let current = ordered[head];
        head += 1;
        release_heap_dependents(&dependents[current], &mut indegree, &mut ordered);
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
