//! Exact pointwise map fusion (`Map -> Map` inlining and `Map(square) -> Reduce(Sum)` folding
//! into `Reduce(SumOfSquares)`).

use std::collections::HashMap;

use cubecl::tile::Monoid;
use cubek_std::expr::{BinaryOp, ExprInput, ExprNode, ExprTree, ReductionAlgebra, UnaryOp};

use crate::problem::{ProblemComposition, ProblemNode, ValueId};
use crate::rewrite::compact::{compact_composition, consumer_counts};

/// Rewrites single-use `Map -> Map` chains and `Map(square) -> Reduce(Sum)` into fused nodes.
pub struct MapFuser;

impl MapFuser {
    /// Fuse eligible `Map` chains in `problem`, preserving exact semantics.
    pub fn fuse<E: Clone>(problem: &ProblemComposition<E>) -> ProblemComposition<E> {
        let uses = consumer_counts(problem);
        let mut live_maps: HashMap<ValueId, (Vec<ValueId>, ExprTree)> = HashMap::new();
        let mut dropped: Vec<ValueId> = Vec::new();
        let mut rewritten_nodes: Vec<Option<ProblemNode<E>>> = Vec::with_capacity(problem.nodes.len());
        let mut node_index_of: HashMap<ValueId, usize> = HashMap::new();

        for node in &problem.nodes {
            let new_node = rewrite_one_node(
                problem,
                node,
                &uses,
                &mut live_maps,
                &mut dropped,
                &mut rewritten_nodes,
                &node_index_of,
            );
            let idx = rewritten_nodes.len();
            if let ProblemNode::Map { out, .. } = &new_node {
                node_index_of.insert(*out, idx);
            }
            rewritten_nodes.push(Some(new_node));
        }

        let kept: Vec<ProblemNode<E>> = rewritten_nodes.into_iter().flatten().collect();
        compact_composition(problem, kept, &dropped)
    }
}

fn rewrite_one_node<E: Clone>(
    problem: &ProblemComposition<E>,
    node: &ProblemNode<E>,
    uses: &[usize],
    live_maps: &mut HashMap<ValueId, (Vec<ValueId>, ExprTree)>,
    dropped: &mut Vec<ValueId>,
    rewritten_nodes: &mut [Option<ProblemNode<E>>],
    node_index_of: &HashMap<ValueId, usize>,
) -> ProblemNode<E> {
    match node {
        ProblemNode::Map { inputs, expr, out } => fuse_map_node(
            problem,
            inputs,
            expr,
            *out,
            uses,
            live_maps,
            dropped,
            rewritten_nodes,
            node_index_of,
        ),
        ProblemNode::Reduce {
            algebra: ReductionAlgebra::Scalar(Monoid::Sum),
            dims,
            input,
            auxiliary: None,
            out,
        } => fold_unary_reduce(
            problem,
            dims,
            *input,
            *out,
            Monoid::Sum,
            ReductionAlgebra::SumOfSquares,
            is_square_expr,
            uses,
            live_maps,
            dropped,
            rewritten_nodes,
            node_index_of,
        ),
        ProblemNode::Reduce {
            algebra: ReductionAlgebra::Scalar(Monoid::Max),
            dims,
            input,
            auxiliary: None,
            out,
        } => fold_unary_reduce(
            problem,
            dims,
            *input,
            *out,
            Monoid::Max,
            ReductionAlgebra::MaxAbs,
            is_abs_expr,
            uses,
            live_maps,
            dropped,
            rewritten_nodes,
            node_index_of,
        ),
        other => other.clone(),
    }
}

#[allow(clippy::too_many_arguments)]
fn fuse_map_node<E: Clone>(
    problem: &ProblemComposition<E>,
    inputs: &[ValueId],
    expr: &ExprTree,
    out: ValueId,
    uses: &[usize],
    live_maps: &mut HashMap<ValueId, (Vec<ValueId>, ExprTree)>,
    dropped: &mut Vec<ValueId>,
    rewritten_nodes: &mut [Option<ProblemNode<E>>],
    node_index_of: &HashMap<ValueId, usize>,
) -> ProblemNode<E> {
    let mut new_inputs = inputs.to_vec();
    let mut new_expr = expr.clone();

    let mut slot_idx = 0usize;
    while slot_idx < new_inputs.len() {
        let vid = new_inputs[slot_idx];
        let can_inline =
            can_inline_map_input(problem, vid, out, slot_idx, &new_expr, uses, live_maps);
        if can_inline {
            let (prod_inputs, prod_expr) = live_maps.remove(&vid).expect("checked live");
            inline_producer(&mut new_inputs, &mut new_expr, slot_idx, &prod_inputs, &prod_expr);
            drop_producer(vid, dropped, rewritten_nodes, node_index_of);
        } else {
            slot_idx += 1;
        }
    }

    if !problem.is_output(out) {
        live_maps.insert(out, (new_inputs.clone(), new_expr.clone()));
    }
    ProblemNode::Map {
        inputs: new_inputs,
        expr: new_expr,
        out,
    }
}

fn can_inline_map_input<E>(
    problem: &ProblemComposition<E>,
    vid: ValueId,
    consumer_out: ValueId,
    slot_idx: usize,
    consumer_expr: &ExprTree,
    uses: &[usize],
    live_maps: &HashMap<ValueId, (Vec<ValueId>, ExprTree)>,
) -> bool {
    let slot = ExprInput(slot_idx as u16);
    if uses[usize::from(vid.0)] != 1
        || problem.is_output(vid)
        || consumer_expr.restricts_input(slot)
    {
        return false;
    }
    let Some((prod_inputs, prod_expr)) = live_maps.get(&vid) else {
        return false;
    };
    let prod_dims = &problem.value(vid).dimensions;
    let cons_dims = &problem.value(consumer_out).dimensions;
    let inputs_preserved = prod_inputs.iter().all(|&in_id| {
        problem.value(in_id).dimensions.iter().all(|d| {
            !cons_dims.contains(d) || prod_dims.contains(d)
        })
    });
    let coords_preserved = prod_expr.nodes.iter().all(|node| match node {
        ExprNode::Coord(d) => !cons_dims.contains(d) || prod_dims.contains(d),
        _ => true,
    });
    inputs_preserved && coords_preserved
}

fn inline_producer(
    new_inputs: &mut Vec<ValueId>,
    new_expr: &mut ExprTree,
    slot_idx: usize,
    prod_inputs: &[ValueId],
    prod_expr: &ExprTree,
) {
    let slot = ExprInput(slot_idx as u16);
    let offset = new_inputs.len() as u16;
    new_inputs.extend_from_slice(prod_inputs);
    *new_expr = new_expr.inline_input(slot, prod_expr, offset);
    new_inputs.remove(slot_idx);
    let table: Vec<u16> = (0..=new_inputs.len())
        .map(|i| shift_removed_slot(i, slot_idx))
        .collect();
    *new_expr = new_expr.remap_inputs(&table);
}

fn shift_removed_slot(index: usize, removed: usize) -> u16 {
    if index > removed {
        (index - 1) as u16
    } else {
        index as u16
    }
}

#[allow(clippy::too_many_arguments)]
fn fold_unary_reduce<E: Clone>(
    problem: &ProblemComposition<E>,
    dims: &[cubecl::tile::Dimension],
    input: ValueId,
    out: ValueId,
    original: Monoid,
    folded: ReductionAlgebra,
    matches_expr: fn(&ExprTree) -> bool,
    uses: &[usize],
    live_maps: &mut HashMap<ValueId, (Vec<ValueId>, ExprTree)>,
    dropped: &mut Vec<ValueId>,
    rewritten_nodes: &mut [Option<ProblemNode<E>>],
    node_index_of: &HashMap<ValueId, usize>,
) -> ProblemNode<E> {
    let folded_source = find_unary_source(problem, input, matches_expr, uses, live_maps);
    match folded_source {
        Some(source) => {
            live_maps.remove(&input);
            drop_producer(input, dropped, rewritten_nodes, node_index_of);
            ProblemNode::Reduce {
                algebra: folded,
                dims: dims.to_vec(),
                input: source,
                auxiliary: None,
                out,
            }
        }
        None => ProblemNode::Reduce {
            algebra: ReductionAlgebra::Scalar(original),
            dims: dims.to_vec(),
            input,
            auxiliary: None,
            out,
        },
    }
}

fn find_unary_source<E>(
    problem: &ProblemComposition<E>,
    input: ValueId,
    matches_expr: fn(&ExprTree) -> bool,
    uses: &[usize],
    live_maps: &HashMap<ValueId, (Vec<ValueId>, ExprTree)>,
) -> Option<ValueId> {
    if uses[usize::from(input.0)] != 1 || problem.is_output(input) {
        return None;
    }
    let (prod_inputs, prod_expr) = live_maps.get(&input)?;
    if prod_inputs.len() != 1 || !matches_expr(prod_expr) {
        return None;
    }
    let src = prod_inputs[0];
    let same_dims = problem.value(src).same_dimensions(problem.value(input));
    same_dims.then_some(src)
}

fn is_abs_expr(expr: &ExprTree) -> bool {
    let Some(ExprNode::Unary {
        op: UnaryOp::Abs,
        operand,
    }) = expr.nodes.get(usize::from(expr.root.0))
    else {
        return false;
    };
    matches!(
        expr.nodes.get(usize::from(operand.0)),
        Some(ExprNode::Input(ExprInput(0)))
    )
}

fn drop_producer<E>(
    vid: ValueId,
    dropped: &mut Vec<ValueId>,
    rewritten_nodes: &mut [Option<ProblemNode<E>>],
    node_index_of: &HashMap<ValueId, usize>,
) {
    dropped.push(vid);
    if let Some(&idx) = node_index_of.get(&vid) {
        rewritten_nodes[idx] = None;
    }
}

fn is_square_expr(expr: &ExprTree) -> bool {
    let Some(ExprNode::Binary {
        op: BinaryOp::Mul,
        lhs,
        rhs,
    }) = expr.nodes.get(usize::from(expr.root.0))
    else {
        return false;
    };
    matches!(
        (
            expr.nodes.get(usize::from(lhs.0)),
            expr.nodes.get(usize::from(rhs.0))
        ),
        (
            Some(ExprNode::Input(ExprInput(0))),
            Some(ExprNode::Input(ExprInput(0)))
        )
    )
}

#[cfg(test)]
mod tests {
    use cubecl::tile::{Dimension, Monoid, Space};

    use super::*;

    const R: Dimension = Dimension(0);
    const D: Dimension = Dimension(1);

    #[test]
    fn folds_square_into_sum_of_squares() {
        let mut pc = ProblemComposition::<()>::builder(Space::new(&[(R, 4), (D, 8)]));
        let x = pc.input(&[R, D]);
        let sq = pc.map(&[x], |e, [x]| e.mul(x, x));
        let sum = pc.reduce(Monoid::Sum, &[D], sq);
        pc.output(sum);
        let comp = pc.build().expect("valid");

        let fused = MapFuser::fuse(&comp);
        assert_eq!(fused.nodes.len(), 1);
        assert!(matches!(
            fused.nodes[0],
            ProblemNode::Reduce {
                algebra: ReductionAlgebra::SumOfSquares,
                input: ValueId(0),
                ..
            }
        ));
    }

    #[test]
    fn folds_abs_into_max_abs() {
        let mut pc = ProblemComposition::<()>::builder(Space::new(&[(R, 4), (D, 8)]));
        let x = pc.input(&[R, D]);
        let abs_x = pc.map(&[x], |e, [x]| e.abs(x));
        let max = pc.reduce(Monoid::Max, &[D], abs_x);
        pc.output(max);
        let comp = pc.build().expect("valid");

        let fused = MapFuser::fuse(&comp);
        assert_eq!(fused.nodes.len(), 1);
        assert!(matches!(
            fused.nodes[0],
            ProblemNode::Reduce {
                algebra: ReductionAlgebra::MaxAbs,
                input: ValueId(0),
                ..
            }
        ));
    }

    #[test]
    fn three_node_add_square_reduce_keeps_add_semantics() {
        let mut pc = ProblemComposition::<()>::builder(Space::new(&[(R, 4), (D, 8)]));
        let a = pc.input(&[R, D]);
        let c = pc.input(&[R, D]);
        let sum = pc.map(&[a, c], |e, [a, c]| e.add(a, c));
        let sq = pc.map(&[sum], |e, [s]| e.mul(s, s));
        let total = pc.reduce(Monoid::Sum, &[D], sq);
        pc.output(total);
        let comp = pc.build().expect("valid");

        let fused = MapFuser::fuse(&comp);
        assert!(fused.validate().is_ok());
        // Add + Square fuse into one Map(square(a + c)) followed by Reduce(Sum); Add is never dropped.
        assert_eq!(fused.nodes.len(), 2);
        assert!(matches!(fused.nodes[0], ProblemNode::Map { .. }));
        assert!(matches!(
            fused.nodes[1],
            ProblemNode::Reduce {
                algebra: ReductionAlgebra::Scalar(Monoid::Sum),
                ..
            }
        ));
    }
}
