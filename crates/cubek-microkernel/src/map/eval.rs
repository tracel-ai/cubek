//! Compile-time [`ExprTree`] scalar evaluator for pointwise map microkernels.

use cubecl::{self as cubecl, cube, prelude::*};
use cubek_std::expr::{BinaryOp, ExprNode, ExprTree, UnaryOp};

/// Gate threshold below which `(-x).exp()` overflows `f32` to `+Inf`, so `silu(x) = 0.0`.
const SILU_UNDERFLOW: f32 = -88.7f32;
/// Numeric representation of boolean `true` for comparison operators.
const TRUE_F32: f32 = 1.0f32;
/// Numeric representation of boolean `false` for comparison operators.
const FALSE_F32: f32 = 0.0f32;

/// Evaluate `expr` at one point in `f32`, unrolling every [`ExprNode`] at compile time into SSA
/// registers.
///
/// # Assumptions
///
/// - `expr.is_valid()` holds.
/// - `inputs` covers every `ExprInput` referenced by `ExprNode::Input`.
/// - `restricted` has one `f32` entry per `ExprNode::Restrict` in `expr`, ordered by node index.
/// - `coords` has one `f32` entry per `ExprNode::Coord` in `expr`, ordered by node index.
/// - `scalars` covers every `ScalarId` referenced by `ExprNode::Scalar`.
///
/// # Guarantees
///
/// Evaluates each DAG node once with zero GPU runtime dispatch and returns the root `f32` value.
#[allow(
    clippy::needless_range_loop,
    reason = "cube #[unroll] loops require integer range iteration"
)]
#[cube]
pub fn eval_expr_f32(
    #[comptime] expr: ExprTree,
    inputs: &Sequence<f32>,
    restricted: &Sequence<f32>,
    coords: &Sequence<f32>,
    scalars: &Sequence<f32>,
) -> f32 {
    let mut values = Sequence::<f32>::new();
    let count = comptime!(expr.nodes.len());
    let mut restrict_cursor = comptime!(0usize);
    let mut coord_cursor = comptime!(0usize);

    #[unroll]
    for idx in 0..count {
        let node = comptime!(expr.nodes[idx].clone());
        let r_idx = comptime!(restrict_cursor);
        let c_idx = comptime!(coord_cursor);
        comptime!({
            if matches!(node, ExprNode::Restrict { .. }) {
                restrict_cursor += 1;
            }
            if matches!(node, ExprNode::Coord(_)) {
                coord_cursor += 1;
            }
        });
        let val = eval_node_f32(node, &values, inputs, restricted, coords, scalars, r_idx, c_idx);
        values.push(val);
    }

    *values.index(comptime!(usize::from(expr.root.0)))
}

#[cube]
fn eval_node_f32(
    #[comptime] node: ExprNode,
    values: &Sequence<f32>,
    inputs: &Sequence<f32>,
    restricted: &Sequence<f32>,
    coords: &Sequence<f32>,
    scalars: &Sequence<f32>,
    #[comptime] restrict_idx: usize,
    #[comptime] coord_idx: usize,
) -> f32 {
    match comptime!(node) {
        ExprNode::Input(input) => *inputs.index(comptime!(usize::from(input.0))),
        ExprNode::Restrict { .. } => *restricted.index(restrict_idx),
        ExprNode::Coord(_) => *coords.index(coord_idx),
        ExprNode::Scalar(scalar) => *scalars.index(comptime!(usize::from(scalar.0))),
        ExprNode::ConstantBits(bits) => f32::new(comptime!(f64::from(f32::from_bits(bits)))),
        ExprNode::Unary { op, operand } => {
            eval_unary_f32(op, *values.index(comptime!(usize::from(operand.0))))
        }
        ExprNode::Binary { op, lhs, rhs } => eval_binary_f32(
            op,
            *values.index(comptime!(usize::from(lhs.0))),
            *values.index(comptime!(usize::from(rhs.0))),
        ),
        ExprNode::Select {
            cond,
            then_val,
            else_val,
        } => select(
            *values.index(comptime!(usize::from(cond.0))) != FALSE_F32,
            *values.index(comptime!(usize::from(then_val.0))),
            *values.index(comptime!(usize::from(else_val.0))),
        ),
        ExprNode::Cast { operand, to } => {
            eval_cast_f32(*values.index(comptime!(usize::from(operand.0))), to)
        }
    }
}

#[cube]
fn eval_cast_f32(x: f32, #[comptime] to: cubecl::ir::ElemType) -> f32 {
    let define!(Target) = to;
    f32::cast_from(Target::cast_from(x))
}

#[cube]
fn eval_unary_f32(#[comptime] op: UnaryOp, x: f32) -> f32 {
    match comptime!(op) {
        UnaryOp::Neg => -x,
        UnaryOp::Abs => x.abs(),
        UnaryOp::Exp => x.exp(),
        UnaryOp::Exp2 => x.exp2(),
        UnaryOp::Ln => x.ln(),
        UnaryOp::Sqrt => x.sqrt(),
        UnaryOp::Rsqrt => x.sqrt().recip(),
        UnaryOp::Tanh => x.tanh(),
        UnaryOp::Relu => select(x > FALSE_F32, x, FALSE_F32),
        UnaryOp::Silu => select(x < SILU_UNDERFLOW, FALSE_F32, x / (TRUE_F32 + (-x).exp())),
        UnaryOp::Recip => x.recip(),
        UnaryOp::Round => x.round(),
    }
}

#[cube]
fn eval_binary_f32(#[comptime] op: BinaryOp, a: f32, b: f32) -> f32 {
    match comptime!(op) {
        BinaryOp::Add => a + b,
        BinaryOp::Sub => a - b,
        BinaryOp::Mul => a * b,
        BinaryOp::Div => a / b,
        BinaryOp::Max => a.max(b),
        BinaryOp::Min => a.min(b),
        BinaryOp::Gt => select(a > b, TRUE_F32, FALSE_F32),
        BinaryOp::Ge => select(a >= b, TRUE_F32, FALSE_F32),
        BinaryOp::Lt => select(a < b, TRUE_F32, FALSE_F32),
        BinaryOp::Le => select(a <= b, TRUE_F32, FALSE_F32),
        BinaryOp::Eq => select(a == b, TRUE_F32, FALSE_F32),
    }
}
