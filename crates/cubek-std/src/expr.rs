//! Pointwise scalar expression trees ([`ExprTree`]) and compound reduction algebras
//! ([`ReductionAlgebra`]).

use cubecl::ir::ElemType;
use cubecl::tile::{Dimension, Monoid};

/// Index of a node within an [`ExprTree`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ExprId(pub u16);

/// Index of an input operand to an [`ExprTree`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ExprInput(pub u16);

/// Index of a runtime scalar argument to an [`ExprTree`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ScalarId(pub u16);

/// Unary scalar operation inside a [`Pointwise Map`](ExprTree).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UnaryOp {
    Neg,
    Abs,
    Exp,
    Exp2,
    Ln,
    Sqrt,
    Rsqrt,
    Tanh,
    Relu,
    Silu,
    Recip,
    Round,
}

/// Binary scalar operation inside a [`Pointwise Map`](ExprTree).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Max,
    Min,
    Gt,
    Ge,
    Lt,
    Le,
    Eq,
}

/// One node in a flat, topologically ordered [`ExprTree`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ExprNode {
    /// Value of input operand `input` at the current point.
    Input(ExprInput),
    /// Value of input operand `input` restricted to `index` along role `dimension`.
    Restrict {
        input: ExprInput,
        dimension: Dimension,
        index: u32,
    },
    /// Coordinate of the current point along `dimension` (as `f32`).
    Coord(Dimension),
    /// Runtime scalar parameter `scalar` (as `f32`).
    Scalar(ScalarId),
    /// Compile-time `f32` constant stored as IEEE-754 bits for exact `Eq`/`Hash`.
    ConstantBits(u32),
    /// Unary scalar operation applied to `operand`.
    Unary { op: UnaryOp, operand: ExprId },
    /// Binary scalar operation applied to `(lhs, rhs)`.
    Binary {
        op: BinaryOp,
        lhs: ExprId,
        rhs: ExprId,
    },
    /// Conditional selection (`if cond != 0.0 { then_val } else { else_val }`).
    Select {
        cond: ExprId,
        then_val: ExprId,
        else_val: ExprId,
    },
    /// Explicit element cast (e.g. `f32 -> f16`, `f32 -> bf16`, `f32 -> e2m1`).
    Cast { operand: ExprId, to: ElemType },
}

/// A flat, acyclic scalar expression evaluated independently at every point of a space.
///
/// # Assumptions
///
/// Every [`ExprId`] referenced by a node is strictly smaller than that node's index in `nodes`.
///
/// # Guarantees
///
/// Evaluating `nodes` in order produces the root result at `root` with zero cyclic dependencies.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ExprTree {
    pub nodes: Vec<ExprNode>,
    pub root: ExprId,
}

impl ExprTree {
    /// Identity expression returning input 0 unchanged.
    pub fn identity() -> Self {
        Self {
            nodes: vec![ExprNode::Input(ExprInput(0))],
            root: ExprId(0),
        }
    }

    /// Constant expression returning `value`.
    pub fn constant(value: f32) -> Self {
        Self {
            nodes: vec![ExprNode::ConstantBits(value.to_bits())],
            root: ExprId(0),
        }
    }

    /// `silu(input[0]) * input[1]`.
    pub fn swiglu() -> Self {
        Self {
            nodes: vec![
                ExprNode::Input(ExprInput(0)),
                ExprNode::Input(ExprInput(1)),
                ExprNode::Unary {
                    op: UnaryOp::Silu,
                    operand: ExprId(0),
                },
                ExprNode::Binary {
                    op: BinaryOp::Mul,
                    lhs: ExprId(2),
                    rhs: ExprId(1),
                },
            ],
            root: ExprId(3),
        }
    }

    /// `silu(restrict(input[0], role, 0)) * restrict(input[0], role, 1)`.
    pub fn swiglu_paired(role: Dimension) -> Self {
        Self {
            nodes: vec![
                ExprNode::Restrict {
                    input: ExprInput(0),
                    dimension: role,
                    index: 0,
                },
                ExprNode::Restrict {
                    input: ExprInput(0),
                    dimension: role,
                    index: 1,
                },
                ExprNode::Unary {
                    op: UnaryOp::Silu,
                    operand: ExprId(0),
                },
                ExprNode::Binary {
                    op: BinaryOp::Mul,
                    lhs: ExprId(2),
                    rhs: ExprId(1),
                },
            ],
            root: ExprId(3),
        }
    }

    /// `input[0] + input[1]`.
    pub fn add() -> Self {
        Self {
            nodes: vec![
                ExprNode::Input(ExprInput(0)),
                ExprNode::Input(ExprInput(1)),
                ExprNode::Binary {
                    op: BinaryOp::Add,
                    lhs: ExprId(0),
                    rhs: ExprId(1),
                },
            ],
            root: ExprId(2),
        }
    }

    /// `input[0] * input[1]`.
    pub fn mul() -> Self {
        Self {
            nodes: vec![
                ExprNode::Input(ExprInput(0)),
                ExprNode::Input(ExprInput(1)),
                ExprNode::Binary {
                    op: BinaryOp::Mul,
                    lhs: ExprId(0),
                    rhs: ExprId(1),
                },
            ],
            root: ExprId(2),
        }
    }

    /// `input[0] * input[0]`.
    pub fn square() -> Self {
        Self {
            nodes: vec![
                ExprNode::Input(ExprInput(0)),
                ExprNode::Binary {
                    op: BinaryOp::Mul,
                    lhs: ExprId(0),
                    rhs: ExprId(0),
                },
            ],
            root: ExprId(1),
        }
    }

    /// `input[0] * rsqrt(input[1] * inv_dim + eps) * input[2]` (RMSNorm epilogue).
    pub fn rms_norm_scale(inv_dim: f32, eps: f32) -> Self {
        Self {
            nodes: vec![
                ExprNode::Input(ExprInput(0)), // 0: x
                ExprNode::Input(ExprInput(1)), // 1: sum_sq
                ExprNode::Input(ExprInput(2)), // 2: weight
                ExprNode::ConstantBits(inv_dim.to_bits()), // 3
                ExprNode::ConstantBits(eps.to_bits()), // 4
                ExprNode::Binary {
                    op: BinaryOp::Mul,
                    lhs: ExprId(1),
                    rhs: ExprId(3),
                }, // 5: mean_sq
                ExprNode::Binary {
                    op: BinaryOp::Add,
                    lhs: ExprId(5),
                    rhs: ExprId(4),
                }, // 6: mean_sq + eps
                ExprNode::Unary {
                    op: UnaryOp::Rsqrt,
                    operand: ExprId(6),
                }, // 7: rsqrt
                ExprNode::Binary {
                    op: BinaryOp::Mul,
                    lhs: ExprId(0),
                    rhs: ExprId(7),
                }, // 8: x * rsqrt
                ExprNode::Binary {
                    op: BinaryOp::Mul,
                    lhs: ExprId(8),
                    rhs: ExprId(2),
                }, // 9: x * rsqrt * weight
            ],
            root: ExprId(9),
        }
    }

    /// Check that all node references are strictly topological and `root` is in bounds.
    pub fn is_valid(&self) -> bool {
        if self.nodes.is_empty() || usize::from(self.root.0) >= self.nodes.len() {
            return false;
        }
        for (i, node) in self.nodes.iter().enumerate() {
            let ok = match *node {
                ExprNode::Input(_)
                | ExprNode::Restrict { .. }
                | ExprNode::Coord(_)
                | ExprNode::Scalar(_)
                | ExprNode::ConstantBits(_) => true,
                ExprNode::Unary { operand, .. } | ExprNode::Cast { operand, .. } => {
                    usize::from(operand.0) < i
                }
                ExprNode::Binary { lhs, rhs, .. } => {
                    usize::from(lhs.0) < i && usize::from(rhs.0) < i
                }
                ExprNode::Select {
                    cond,
                    then_val,
                    else_val,
                } => {
                    usize::from(cond.0) < i
                        && usize::from(then_val.0) < i
                        && usize::from(else_val.0) < i
                }
            };
            if !ok {
                return false;
            }
        }
        true
    }

    /// Compose `self` after `producer`, substituting every reference to `ExprInput(input_slot)`
    /// in `self` with `producer`'s root while shifting `producer`'s inputs by `input_offset`.
    pub fn inline_input(&self, input_slot: ExprInput, producer: &Self, input_offset: u16) -> Self {
        let mut nodes = Vec::with_capacity(self.nodes.len() + producer.nodes.len());
        let prod_base = 0u16;
        for node in &producer.nodes {
            nodes.push(remap_expr_node(node, prod_base, input_offset));
        }
        let prod_root = ExprId(producer.root.0);
        let mut mapping = Vec::with_capacity(self.nodes.len());
        for node in &self.nodes {
            match *node {
                ExprNode::Input(slot) if slot == input_slot => {
                    mapping.push(prod_root);
                }
                ref other => {
                    let mapped = remap_with_table(other, &mapping);
                    let id = ExprId(nodes.len() as u16);
                    nodes.push(mapped);
                    mapping.push(id);
                }
            }
        }
        let root = mapping[usize::from(self.root.0)];
        Self { nodes, root }
    }

    /// Remap every `ExprNode::Input` and `ExprNode::Restrict` input index via `table`.
    pub fn remap_inputs(&self, table: &[u16]) -> Self {
        let nodes = self
            .nodes
            .iter()
            .map(|node| match node {
                ExprNode::Input(ExprInput(i)) => {
                    ExprNode::Input(ExprInput(table[usize::from(*i)]))
                }
                ExprNode::Restrict {
                    input: ExprInput(i),
                    dimension,
                    index,
                } => ExprNode::Restrict {
                    input: ExprInput(table[usize::from(*i)]),
                    dimension: *dimension,
                    index: *index,
                },
                other => other.clone(),
            })
            .collect();
        Self {
            nodes,
            root: self.root,
        }
    }

    /// Returns whether any `ExprNode::Restrict` in `self` references `slot`.
    pub fn restricts_input(&self, slot: ExprInput) -> bool {
        self.nodes.iter().any(|node| {
            matches!(
                node,
                ExprNode::Restrict { input, .. } if *input == slot
            )
        })
    }

    /// Evaluate this expression tree in `f64` on the host for reference validation.
    pub fn eval_f64(
        &self,
        inputs: &[f64],
        restricted: &dyn Fn(ExprInput, Dimension, u32) -> f64,
        coords: &dyn Fn(Dimension) -> usize,
        scalars: &[f64],
    ) -> f64 {
        let mut values = Vec::with_capacity(self.nodes.len());
        for node in &self.nodes {
            let val = match *node {
                ExprNode::Input(idx) => inputs[usize::from(idx.0)],
                ExprNode::Restrict {
                    input,
                    dimension,
                    index,
                } => restricted(input, dimension, index),
                ExprNode::Coord(dim) => coords(dim) as f64,
                ExprNode::Scalar(id) => scalars[usize::from(id.0)],
                ExprNode::ConstantBits(bits) => f64::from(f32::from_bits(bits)),
                ExprNode::Unary { op, operand } => eval_unary_f64(op, values[usize::from(operand.0)]),
                ExprNode::Binary { op, lhs, rhs } => eval_binary_f64(
                    op,
                    values[usize::from(lhs.0)],
                    values[usize::from(rhs.0)],
                ),
                ExprNode::Select {
                    cond,
                    then_val,
                    else_val,
                } => {
                    if values[usize::from(cond.0)] != 0.0 {
                        values[usize::from(then_val.0)]
                    } else {
                        values[usize::from(else_val.0)]
                    }
                }
                ExprNode::Cast { operand, .. } => values[usize::from(operand.0)],
            };
            values.push(val);
        }
        values[usize::from(self.root.0)]
    }
}

/// The associative algebra used by a [`Reduction`](crate::microkernel::ElementaryKind::Reduction),
/// [`Scan`](crate::microkernel::ElementaryKind::Scan), or
/// [`Scatter`](crate::microkernel::ElementaryKind::Scatter) node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReductionAlgebra {
    /// Scalar monoid from `cubecl-tile` (`Sum`, `Prod`, `Max`, `Min`).
    Scalar(Monoid),
    /// Maximum absolute magnitude (`max(acc, |x|)`), identity `0.0`.
    MaxAbs,
    /// Sum of squares (`acc + x * x`), identity `0.0`.
    SumOfSquares,
    /// Value-index pair selecting the largest value (lowest index on tie).
    ArgMax,
    /// Value-index pair selecting the smallest value (lowest index on tie).
    ArgMin,
    /// Chan's single-pass `(count, mean, m2)` variance monoid.
    Welford,
    /// Milakov-Gimelshein `(max, sum_exp)` online softmax monoid.
    OnlineSoftmax,
    /// Coupled `(max, sum_exp, weighted_out)` product monoid for fused attention.
    OnlineSoftmaxProduct,
    /// Sorted top-`k` `(value, index)` list merge monoid.
    TopK { k: u32 },
}

fn eval_unary_f64(op: UnaryOp, x: f64) -> f64 {
    match op {
        UnaryOp::Neg => -x,
        UnaryOp::Abs => x.abs(),
        UnaryOp::Exp => x.exp(),
        UnaryOp::Exp2 => x.exp2(),
        UnaryOp::Ln => x.ln(),
        UnaryOp::Sqrt => x.sqrt(),
        UnaryOp::Rsqrt => 1.0 / x.sqrt(),
        UnaryOp::Tanh => x.tanh(),
        UnaryOp::Relu => x.max(0.0),
        UnaryOp::Silu => {
            if x < -88.7 {
                0.0
            } else {
                x / (1.0 + (-x).exp())
            }
        }
        UnaryOp::Recip => 1.0 / x,
        UnaryOp::Round => x.round(),
    }
}

fn eval_binary_f64(op: BinaryOp, a: f64, b: f64) -> f64 {
    match op {
        BinaryOp::Add => a + b,
        BinaryOp::Sub => a - b,
        BinaryOp::Mul => a * b,
        BinaryOp::Div => a / b,
        BinaryOp::Max => {
            if a.is_nan() || b.is_nan() {
                f64::NAN
            } else {
                a.max(b)
            }
        }
        BinaryOp::Min => {
            if a.is_nan() || b.is_nan() {
                f64::NAN
            } else {
                a.min(b)
            }
        }
        BinaryOp::Gt => f64::from(u8::from(a > b)),
        BinaryOp::Ge => f64::from(u8::from(a >= b)),
        BinaryOp::Lt => f64::from(u8::from(a < b)),
        BinaryOp::Le => f64::from(u8::from(a <= b)),
        BinaryOp::Eq => f64::from(u8::from(a == b)),
    }
}

fn remap_expr_node(node: &ExprNode, id_offset: u16, input_offset: u16) -> ExprNode {
    match *node {
        ExprNode::Input(ExprInput(i)) => ExprNode::Input(ExprInput(i + input_offset)),
        ExprNode::Restrict {
            input: ExprInput(i),
            dimension,
            index,
        } => ExprNode::Restrict {
            input: ExprInput(i + input_offset),
            dimension,
            index,
        },
        ExprNode::Coord(d) => ExprNode::Coord(d),
        ExprNode::Scalar(s) => ExprNode::Scalar(s),
        ExprNode::ConstantBits(b) => ExprNode::ConstantBits(b),
        ExprNode::Unary { op, operand } => ExprNode::Unary {
            op,
            operand: ExprId(operand.0 + id_offset),
        },
        ExprNode::Binary { op, lhs, rhs } => ExprNode::Binary {
            op,
            lhs: ExprId(lhs.0 + id_offset),
            rhs: ExprId(rhs.0 + id_offset),
        },
        ExprNode::Select {
            cond,
            then_val,
            else_val,
        } => ExprNode::Select {
            cond: ExprId(cond.0 + id_offset),
            then_val: ExprId(then_val.0 + id_offset),
            else_val: ExprId(else_val.0 + id_offset),
        },
        ExprNode::Cast { operand, to } => ExprNode::Cast {
            operand: ExprId(operand.0 + id_offset),
            to,
        },
    }
}

fn remap_with_table(node: &ExprNode, table: &[ExprId]) -> ExprNode {
    match *node {
        ExprNode::Input(i) => ExprNode::Input(i),
        ExprNode::Restrict {
            input,
            dimension,
            index,
        } => ExprNode::Restrict {
            input,
            dimension,
            index,
        },
        ExprNode::Coord(d) => ExprNode::Coord(d),
        ExprNode::Scalar(s) => ExprNode::Scalar(s),
        ExprNode::ConstantBits(b) => ExprNode::ConstantBits(b),
        ExprNode::Unary { op, operand } => ExprNode::Unary {
            op,
            operand: table[usize::from(operand.0)],
        },
        ExprNode::Binary { op, lhs, rhs } => ExprNode::Binary {
            op,
            lhs: table[usize::from(lhs.0)],
            rhs: table[usize::from(rhs.0)],
        },
        ExprNode::Select {
            cond,
            then_val,
            else_val,
        } => ExprNode::Select {
            cond: table[usize::from(cond.0)],
            then_val: table[usize::from(then_val.0)],
            else_val: table[usize::from(else_val.0)],
        },
        ExprNode::Cast { operand, to } => ExprNode::Cast {
            operand: table[usize::from(operand.0)],
            to,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swiglu_expr_evaluates_accurately() {
        let tree = ExprTree::swiglu();
        assert!(tree.is_valid());
        let out = tree.eval_f64(&[2.0, 3.0], &|_, _, _| 0.0, &|_| 0, &[]);
        let expected = (2.0 / (1.0 + (-2.0f64).exp())) * 3.0;
        assert!((out - expected).abs() < 1e-12);
    }

    #[test]
    fn inline_input_composes_two_maps() {
        let square = ExprTree::square();
        let add = ExprTree::add();
        let composed = add.inline_input(ExprInput(0), &square, 2);
        assert!(composed.is_valid());
        // inputs[2]^2 + inputs[1]
        let out = composed.eval_f64(&[0.0, 5.0, 3.0], &|_, _, _| 0.0, &|_| 0, &[]);
        assert!((out - 14.0).abs() < 1e-12);
    }

    #[test]
    fn invalid_expr_tree_rejected() {
        let bad = ExprTree {
            nodes: vec![ExprNode::Unary {
                op: UnaryOp::Neg,
                operand: ExprId(0),
            }],
            root: ExprId(0),
        };
        assert!(!bad.is_valid());
    }
}
