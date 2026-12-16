//! Legal fusion cut enumeration ([`FusionCut`], [`legal_cuts`]) over a
//! [`ProblemComposition`](crate::problem::ProblemComposition).

use std::collections::HashSet;

use cubecl::tile::{Dimension, Space};
use cubek_std::workspace::WorkspaceSpec;

use crate::problem::{ProblemComposition, ProblemNode, ValueId, ValueSpec};

/// One valid partition of a [`ProblemComposition`] into one or more sequential launch subgraphs,
/// connected through caller-owned [`WorkspaceSpec`] scratch buffers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FusionCut<E = ()> {
    /// Ordered launch subgraphs executing sequentially (each compacted to its own values & space).
    pub launches: Vec<ProblemComposition<E>>,
    /// For each launch `i`, maps local `ValueId(local)` to its parent `ValueId` in the original
    /// composition.
    pub value_maps: Vec<Vec<ValueId>>,
    /// Parent `ValueId`s materialized into scratch memory between consecutive launches.
    pub scratch_values: Vec<ValueId>,
    /// Minimum workspace required to hold all cross-launch scratch tensors.
    pub workspace: WorkspaceSpec,
}

/// Enumerate all legal fusion cuts of `composition`:
/// - Always includes the single-launch fused cut (when structurally valid).
/// - Also emits natural multi-launch cuts at chained `Contract` / `Reduce` boundaries (e.g.
///   2-launch SwiGLU FFN: `gate_up + silu*mul` -> `W_down`, or 2-launch split reductions) so
///   `KernelEstimate` and autotune pick the winner without magic thresholds.
pub fn legal_cuts<E: Clone>(composition: &ProblemComposition<E>) -> Vec<FusionCut<E>> {
    let identity_map: Vec<ValueId> = (0..composition.values.len())
        .map(|i| ValueId(i as u16))
        .collect();
    let mut cuts = vec![FusionCut {
        launches: vec![composition.clone()],
        value_maps: vec![identity_map],
        scratch_values: Vec::new(),
        workspace: WorkspaceSpec::EMPTY,
    }];

    // Find every non-final node whose output feeds a downstream Contract or Reduce:
    // cutting right after that producer yields a clean 2-launch split via Workspace.
    let mut cut_points = Vec::new();
    for (idx, node) in composition.nodes.iter().enumerate() {
        if idx == 0 {
            continue;
        }
        let is_heavy = matches!(
            node,
            ProblemNode::Contract { .. } | ProblemNode::Reduce { .. }
        );
        if !is_heavy {
            continue;
        }
        // Only split if an upstream Contract/Reduce already ran before `idx`.
        let has_upstream_heavy = (0..idx).any(|p| {
            matches!(
                composition.nodes[p],
                ProblemNode::Contract { .. } | ProblemNode::Reduce { .. }
            )
        });
        if has_upstream_heavy {
            cut_points.push(idx);
        }
    }

    for cut_idx in cut_points {
        if let Some(split) = split_at(composition, cut_idx) {
            cuts.push(split);
        }
    }

    cuts
}

/// Compact a slice of `nodes` from `parent` into a self-contained [`ProblemComposition`] over only
/// the values and dimensions those nodes reference, returning `(stage, local_to_parent)`.
fn compact_stage<E: Clone>(
    parent: &ProblemComposition<E>,
    nodes: &[ProblemNode<E>],
    extra_outputs: &HashSet<ValueId>,
    forced_inputs: &HashSet<ValueId>,
) -> (ProblemComposition<E>, Vec<ValueId>) {
    let mut produced: HashSet<ValueId> = HashSet::new();
    let mut used_ids: Vec<ValueId> = Vec::new();
    let mut seen: HashSet<ValueId> = HashSet::new();

    for node in nodes {
        for id in node.input_ids() {
            if seen.insert(id) {
                used_ids.push(id);
            }
        }
        for id in node.output_ids() {
            produced.insert(id);
            if seen.insert(id) {
                used_ids.push(id);
            }
        }
    }
    used_ids.sort();

    let mut parent_to_local = vec![ValueId(0); parent.values.len()];
    let mut local_to_parent = Vec::with_capacity(used_ids.len());
    let mut values = Vec::with_capacity(used_ids.len());
    let mut dim_set: HashSet<Dimension> = HashSet::new();

    for parent_id in used_ids {
        let local_id = ValueId(values.len() as u16);
        parent_to_local[usize::from(parent_id.0)] = local_id;
        local_to_parent.push(parent_id);

        let orig = parent.value(parent_id);
        for &d in &orig.dimensions {
            dim_set.insert(d);
        }
        let is_input =
            !produced.contains(&parent_id) && (orig.is_input || forced_inputs.contains(&parent_id));
        let is_output =
            produced.contains(&parent_id) && (orig.is_output || extra_outputs.contains(&parent_id));
        values.push(ValueSpec {
            dimensions: orig.dimensions.clone(),
            elem: orig.elem,
            scheme: orig.scheme,
            tile_shape: orig.tile_shape.clone(),
            is_input,
            is_output,
            role_dimension: orig.role_dimension,
        });
    }

    let mut space_pairs: Vec<(Dimension, usize)> = Vec::new();
    for i in 0..parent.space.rank() {
        let d = parent.space.dimension_at(i);
        if dim_set.contains(&d) {
            space_pairs.push((d, parent.space.extent(d)));
        }
    }

    let remapped_nodes: Vec<ProblemNode<E>> = nodes
        .iter()
        .map(|node| node.remap_values(&parent_to_local))
        .collect();

    let stage = ProblemComposition {
        space: Space::new(&space_pairs),
        values,
        nodes: remapped_nodes,
        scalar_count: parent.scalar_count,
    };
    (stage, local_to_parent)
}

fn split_at<E: Clone>(
    composition: &ProblemComposition<E>,
    cut_idx: usize,
) -> Option<FusionCut<E>> {
    if cut_idx == 0 || cut_idx >= composition.nodes.len() {
        return None;
    }

    let first_nodes = &composition.nodes[..cut_idx];
    let second_nodes = &composition.nodes[cut_idx..];

    let mut produced_in_first: HashSet<ValueId> = HashSet::new();
    for node in first_nodes {
        for out in node.output_ids() {
            produced_in_first.insert(out);
        }
    }

    let mut read_in_second: HashSet<ValueId> = HashSet::new();
    for node in second_nodes {
        for inp in node.input_ids() {
            read_in_second.insert(inp);
        }
    }

    let mut scratch_values: Vec<ValueId> = produced_in_first
        .intersection(&read_in_second)
        .copied()
        .collect();
    scratch_values.sort();

    if scratch_values.is_empty() {
        return None;
    }

    let scratch_set: HashSet<ValueId> = scratch_values.iter().copied().collect();
    let empty_set: HashSet<ValueId> = HashSet::new();
    let (first, first_map) = compact_stage(composition, first_nodes, &scratch_set, &empty_set);
    let (second, second_map) = compact_stage(composition, second_nodes, &empty_set, &scratch_set);

    let scratch_bytes: u64 = scratch_values
        .iter()
        .map(|&vid| {
            let spec = composition.value(vid);
            let cells: u64 = spec
                .dimensions
                .iter()
                .map(|&d| composition.space.extent(d) as u64)
                .product();
            cells.saturating_mul(spec.elem.size() as u64)
        })
        .sum();

    Some(FusionCut {
        launches: vec![first, second],
        value_maps: vec![first_map, second_map],
        scratch_values,
        workspace: WorkspaceSpec {
            scratch_bytes,
            arrival_counter_count: 0,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::{Dimension, Semiring, Space};
    use cubek_std::expr::ExprTree;

    const M: Dimension = Dimension(0);
    const K: Dimension = Dimension(1);
    const H: Dimension = Dimension(2);
    const N: Dimension = Dimension(3);

    #[test]
    fn swiglu_ffn_yields_one_launch_and_two_launch_cuts() {
        let f16 = ElemType::Float(FloatKind::F16);
        let space = Space::new(&[(M, 16), (K, 64), (H, 128), (N, 64)]);
        let mut g: ProblemComposition = ProblemComposition::new(space);
        let x = g.add_input(ValueSpec::input(vec![M, K], f16));
        let wg = g.add_input(ValueSpec::input(vec![K, H], f16));
        let wu = g.add_input(ValueSpec::input(vec![K, H], f16));
        let wd = g.add_input(ValueSpec::input(vec![H, N], f16));

        let gate = g.contract(Semiring::SumProd, vec![K], x, wg, f16);
        let up = g.contract(Semiring::SumProd, vec![K], x, wu, f16);
        let h = g.map(
            vec![gate, up],
            ExprTree::swiglu(),
            ValueSpec::intermediate(vec![M, H], f16),
        );
        let out = g.contract(Semiring::SumProd, vec![H], h, wd, f16);
        g.mark_output(out);

        let cuts = legal_cuts(&g);
        assert!(cuts.iter().any(|c| c.launches.len() == 1));
        let two_launch = cuts
            .iter()
            .find(|c| c.launches.len() == 2 && c.scratch_values == vec![h])
            .expect("2-launch cut after SwiGLU hidden should exist");
        assert_eq!(two_launch.workspace.scratch_bytes, 16 * 128 * 2);
        assert!(two_launch.launches[0].validate().is_ok());
        assert!(two_launch.launches[1].validate().is_ok());
    }
}
