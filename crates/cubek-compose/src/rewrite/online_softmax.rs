//! Exact algebraic rewrite coupling `Reduce(OnlineSoftmax)` -> `Map(exp(scores - lse))` ->
//! `Contract(probs, V)` into a single `Reduce(OnlineSoftmaxProduct)` node.

use cubecl::tile::Semiring;
use cubek_std::expr::{BinaryOp, ExprInput, ExprNode, ExprTree, ReductionAlgebra, UnaryOp};

use crate::problem::{ProblemComposition, ProblemNode, ValueId};
use crate::rewrite::compact::{compact_composition, consumer_counts};

/// Couples exact unfused softmax-value contractions into `Reduce(OnlineSoftmaxProduct)`.
pub struct OnlineSoftmaxCoupler;

impl OnlineSoftmaxCoupler {
    /// Couple every eligible single-use `OnlineSoftmax -> exp(scores - lse) -> Contract(V)` chain.
    pub fn couple<E: Clone>(problem: &ProblemComposition<E>) -> ProblemComposition<E> {
        let uses = consumer_counts(problem);
        let mut skip_nodes = vec![false; problem.nodes.len()];
        let mut dropped_values = Vec::new();
        let mut replacements: Vec<(usize, ProblemNode<E>)> = Vec::new();

        for (red_idx, node) in problem.nodes.iter().enumerate() {
            if let Some(found) = find_coupled_chain(problem, red_idx, node, &uses, &skip_nodes) {
                skip_nodes[red_idx] = true;
                skip_nodes[found.map_idx] = true;
                dropped_values.push(found.sm_out);
                dropped_values.push(found.probs_out);
                replacements.push((found.contract_idx, found.replacement));
            }
        }

        if replacements.is_empty() {
            return problem.clone();
        }

        let mut new_nodes = Vec::with_capacity(problem.nodes.len());
        for (idx, node) in problem.nodes.iter().enumerate() {
            if skip_nodes[idx] {
                continue;
            }
            let next = replacements
                .iter()
                .find(|(target, _)| *target == idx)
                .map_or_else(|| node.clone(), |(_, rep)| rep.clone());
            new_nodes.push(next);
        }
        compact_composition(problem, new_nodes, &dropped_values)
    }
}

struct CoupledChain<E> {
    map_idx: usize,
    contract_idx: usize,
    sm_out: ValueId,
    probs_out: ValueId,
    replacement: ProblemNode<E>,
}

fn find_coupled_chain<E>(
    problem: &ProblemComposition<E>,
    red_idx: usize,
    node: &ProblemNode<E>,
    uses: &[usize],
    skip_nodes: &[bool],
) -> Option<CoupledChain<E>> {
    let ProblemNode::Reduce {
        algebra: ReductionAlgebra::OnlineSoftmax,
        dims: sm_dims,
        input: scores,
        auxiliary: None,
        out: sm_out,
    } = node
    else {
        return None;
    };
    if problem.is_output(*sm_out) || uses[usize::from(sm_out.0)] != 1 {
        return None;
    }

    let (map_idx, probs_out) = find_exp_sub_map(problem, red_idx, *scores, *sm_out, uses, skip_nodes)?;
    let (contract_idx, values_vid, out_vid) =
        find_value_contract(problem, map_idx, probs_out, sm_dims, skip_nodes)?;

    Some(CoupledChain {
        map_idx,
        contract_idx,
        sm_out: *sm_out,
        probs_out,
        replacement: ProblemNode::Reduce {
            algebra: ReductionAlgebra::OnlineSoftmaxProduct,
            dims: sm_dims.clone(),
            input: *scores,
            auxiliary: Some(values_vid),
            out: out_vid,
        },
    })
}

fn find_exp_sub_map<E>(
    problem: &ProblemComposition<E>,
    red_idx: usize,
    scores: ValueId,
    sm_out: ValueId,
    uses: &[usize],
    skip_nodes: &[bool],
) -> Option<(usize, ValueId)> {
    for (idx, node) in problem.nodes.iter().enumerate().skip(red_idx + 1) {
        if skip_nodes[idx] {
            continue;
        }
        if let ProblemNode::Map { inputs, expr, out } = node
            && !problem.is_output(*out)
            && uses[usize::from(out.0)] == 1
            && is_exact_exp_sub(inputs, expr, scores, sm_out)
        {
            return Some((idx, *out));
        }
    }
    None
}

fn find_value_contract<E>(
    problem: &ProblemComposition<E>,
    map_idx: usize,
    probs_out: ValueId,
    sm_dims: &[cubecl::tile::Dimension],
    skip_nodes: &[bool],
) -> Option<(usize, ValueId, ValueId)> {
    for (idx, node) in problem.nodes.iter().enumerate().skip(map_idx + 1) {
        if skip_nodes[idx] {
            continue;
        }
        if let ProblemNode::Contract {
            semiring: Semiring::SumProd,
            dims,
            lhs,
            rhs,
            out,
        } = node
            && dims == sm_dims
            && (*lhs == probs_out || *rhs == probs_out)
        {
            let values_vid = other_operand(*lhs, *rhs, probs_out);
            return Some((idx, values_vid, *out));
        }
    }
    None
}

fn other_operand(lhs: ValueId, rhs: ValueId, probs: ValueId) -> ValueId {
    if lhs == probs {
        rhs
    } else {
        lhs
    }
}

/// Strictly match `exp(scores - lse)` or `select(scores > -inf, exp(scores - lse), 0.0)` over
/// exactly two inputs `[scores, lse]`.
fn is_exact_exp_sub(
    inputs: &[ValueId],
    expr: &ExprTree,
    scores: ValueId,
    lse: ValueId,
) -> bool {
    if inputs.len() != 2 {
        return false;
    }
    let root = expr.root;
    if is_exp_sub_node(expr, root, inputs, scores, lse) {
        return true;
    }
    let Some(ExprNode::Select {
        cond,
        then_val,
        else_val,
    }) = expr.nodes.get(usize::from(root.0))
    else {
        return false;
    };
    is_gt_neg_inf_node(expr, *cond, inputs, scores)
        && is_exp_sub_node(expr, *then_val, inputs, scores, lse)
        && matches!(
            expr.nodes.get(usize::from(else_val.0)),
            Some(ExprNode::ConstantBits(b)) if f32::from_bits(*b) == 0.0
        )
}

fn is_exp_sub_node(
    expr: &ExprTree,
    node_id: cubek_std::expr::ExprId,
    inputs: &[ValueId],
    scores: ValueId,
    lse: ValueId,
) -> bool {
    let Some(ExprNode::Unary {
        op: UnaryOp::Exp,
        operand,
    }) = expr.nodes.get(usize::from(node_id.0))
    else {
        return false;
    };
    let Some(ExprNode::Binary {
        op: BinaryOp::Sub,
        lhs,
        rhs,
    }) = expr.nodes.get(usize::from(operand.0))
    else {
        return false;
    };
    let (Some(ExprNode::Input(ExprInput(a))), Some(ExprNode::Input(ExprInput(b)))) = (
        expr.nodes.get(usize::from(lhs.0)),
        expr.nodes.get(usize::from(rhs.0)),
    ) else {
        return false;
    };
    inputs.get(usize::from(*a)) == Some(&scores) && inputs.get(usize::from(*b)) == Some(&lse)
}

fn is_gt_neg_inf_node(
    expr: &ExprTree,
    node_id: cubek_std::expr::ExprId,
    inputs: &[ValueId],
    scores: ValueId,
) -> bool {
    let Some(ExprNode::Binary {
        op: BinaryOp::Gt,
        lhs,
        rhs,
    }) = expr.nodes.get(usize::from(node_id.0))
    else {
        return false;
    };
    matches!(
        (
            expr.nodes.get(usize::from(lhs.0)),
            expr.nodes.get(usize::from(rhs.0))
        ),
        (
            Some(ExprNode::Input(ExprInput(a))),
            Some(ExprNode::ConstantBits(b))
        ) if inputs.get(usize::from(*a)) == Some(&scores)
            && f32::from_bits(*b) == f32::NEG_INFINITY
    )
}

#[cfg(test)]
mod tests {
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::{Dimension, Space};

    use super::*;

    const Q: Dimension = Dimension(0);
    const KV: Dimension = Dimension(1);
    const DV: Dimension = Dimension(2);
    const F32: ElemType = ElemType::Float(FloatKind::F32);

    fn exp_sub_expr() -> ExprTree {
        let mut e = ExprTree::builder();
        let s = e.input(0);
        let lse = e.input(1);
        let diff = e.sub(s, lse);
        let out = e.exp(diff);
        e.finish(out)
    }

    #[test]
    fn couples_exact_exp_sub_softmax_chain() {
        let mut b = ProblemComposition::<()>::builder(Space::new(&[(Q, 4), (KV, 8), (DV, 4)]));
        let scores = b.input(&[Q, KV], F32);
        let values = b.input(&[KV, DV], F32);
        let lse = b.reduce(ReductionAlgebra::OnlineSoftmax, &[KV], scores, F32);
        let probs = b.map(&[scores, lse], exp_sub_expr(), &[Q, KV], F32);
        let out = b.contract(Semiring::SumProd, &[KV], probs, values, &[Q, DV], F32);
        b.output(out);
        let comp = b.build().expect("valid");

        let coupled = OnlineSoftmaxCoupler::couple(&comp);
        assert_eq!(coupled.nodes.len(), 1);
        assert!(matches!(
            coupled.nodes[0],
            ProblemNode::Reduce {
                algebra: ReductionAlgebra::OnlineSoftmaxProduct,
                auxiliary: Some(_),
                ..
            }
        ));
    }

    #[test]
    fn does_not_couple_when_map_is_not_exp_sub_or_lse_is_output() {
        let mut b = ProblemComposition::<()>::builder(Space::new(&[(Q, 4), (KV, 8), (DV, 4)]));
        let scores = b.input(&[Q, KV], F32);
        let values = b.input(&[KV, DV], F32);
        let lse = b.reduce(ReductionAlgebra::OnlineSoftmax, &[KV], scores, F32);
        let probs = b.map(&[scores, lse], ExprTree::add(), &[Q, KV], F32);
        let out = b.contract(Semiring::SumProd, &[KV], probs, values, &[Q, DV], F32);
        b.output(out);
        let comp = b.build().expect("valid");
        assert_eq!(OnlineSoftmaxCoupler::couple(&comp).nodes.len(), 3);

        let mut b2 = ProblemComposition::<()>::builder(Space::new(&[(Q, 4), (KV, 8), (DV, 4)]));
        let scores2 = b2.input(&[Q, KV], F32);
        let values2 = b2.input(&[KV, DV], F32);
        let lse2 = b2.reduce(ReductionAlgebra::OnlineSoftmax, &[KV], scores2, F32);
        let probs2 = b2.map(&[scores2, lse2], exp_sub_expr(), &[Q, KV], F32);
        let out2 = b2.contract(Semiring::SumProd, &[KV], probs2, values2, &[Q, DV], F32);
        b2.outputs(&[out2, lse2]);
        let comp2 = b2.build().expect("valid");
        assert_eq!(OnlineSoftmaxCoupler::couple(&comp2).nodes.len(), 3);
    }
}
