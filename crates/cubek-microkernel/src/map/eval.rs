//! Compile-time [`ExprTree`] scalar evaluator for pointwise map microkernels.

use cubecl::{self as cubecl, cube, prelude::*};
use cubek_std::expr::{BinaryOp, ExprNode, ExprTree, UnaryOp};

/// Gate threshold below which `(-x).exp()` overflows `f32` to `+Inf`, so `silu(x) = 0.0`.
const SILU_UNDERFLOW: f32 = -88.7f32;

/// Evaluate `expr` at one point in `f32`, unrolling every [`ExprNode`] at compile time into SSA
/// registers.
///
/// # Assumptions
///
/// - `inputs` has one `f32` entry per `ExprInput` referenced by `ExprNode::Input`.
/// - `restricted` has one `f32` entry per `ExprNode::Restrict` in `expr`, ordered by node index.
/// - `coords` has one `f32` entry per `ExprNode::Coord` in `expr`, ordered by node index.
/// - `scalars` has one `f32` entry per `ScalarId` referenced by `ExprNode::Scalar`.
///
/// # Guarantees
///
/// Evaluates each DAG node at most once with zero GPU runtime dispatch.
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
        let val = match comptime!(node) {
            ExprNode::Input(input) => *inputs.index(comptime!(usize::from(input.0))),
            ExprNode::Restrict { .. } => {
                let pos = comptime!(restrict_cursor);
                comptime!(restrict_cursor += 1);
                *restricted.index(pos)
            }
            ExprNode::Coord(_) => {
                let pos = comptime!(coord_cursor);
                comptime!(coord_cursor += 1);
                *coords.index(pos)
            }
            ExprNode::Scalar(scalar) => *scalars.index(comptime!(usize::from(scalar.0))),
            ExprNode::ConstantBits(bits) => {
                let c = comptime!(f64::from(f32::from_bits(bits)));
                f32::new(c)
            }
            ExprNode::Unary { op, operand } => {
                let x = *values.index(comptime!(usize::from(operand.0)));
                eval_unary_f32(op, x)
            }
            ExprNode::Binary { op, lhs, rhs } => {
                let a = *values.index(comptime!(usize::from(lhs.0)));
                let b = *values.index(comptime!(usize::from(rhs.0)));
                eval_binary_f32(op, a, b)
            }
            ExprNode::Select {
                cond,
                then_val,
                else_val,
            } => {
                let c = *values.index(comptime!(usize::from(cond.0)));
                let t = *values.index(comptime!(usize::from(then_val.0)));
                let f = *values.index(comptime!(usize::from(else_val.0)));
                select(c != 0.0f32, t, f)
            }
            ExprNode::Cast { operand, to } => {
                let x = *values.index(comptime!(usize::from(operand.0)));
                let define!(Target) = to;
                f32::cast_from(Target::cast_from(x))
            }
        };
        values.push(val);
    }

    *values.index(comptime!(usize::from(expr.root.0)))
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
        UnaryOp::Relu => select(x > 0.0f32, x, 0.0f32),
        UnaryOp::Silu => select(x < SILU_UNDERFLOW, 0.0f32, x / (1.0f32 + (-x).exp())),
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
        BinaryOp::Gt => select(a > b, 1.0f32, 0.0f32),
        BinaryOp::Ge => select(a >= b, 1.0f32, 0.0f32),
        BinaryOp::Lt => select(a < b, 1.0f32, 0.0f32),
        BinaryOp::Le => select(a <= b, 1.0f32, 0.0f32),
        BinaryOp::Eq => select(a == b, 1.0f32, 0.0f32),
    }
}
