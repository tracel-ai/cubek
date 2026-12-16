//! Pointwise scalar expression trees ([`ExprTree`]), their builder ([`ExprBuilder`]), and
//! associative reduction algebras ([`ReductionAlgebra`]).

use cubecl::ir::{ElemType, FloatKind, IntKind, UIntKind};
use cubecl::tile::{Dimension, Monoid};

/// Index of a node within an [`ExprTree`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ExprId(pub u16);

/// Index of an input operand to an [`ExprTree`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ExprInput(pub u16);

impl From<u16> for ExprInput {
    fn from(index: u16) -> Self {
        Self(index)
    }
}

/// Index of a runtime scalar argument to an [`ExprTree`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ScalarId(pub u16);

impl From<u16> for ScalarId {
    fn from(index: u16) -> Self {
        Self(index)
    }
}

/// Unary scalar operation inside an [`ExprTree`].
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

/// Binary scalar operation inside an [`ExprTree`].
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
    /// Explicit element cast (e.g. `f32 -> f16`, `f32 -> bf16`, `f32 -> i32`).
    Cast { operand: ExprId, to: ElemType },
}

/// Flat, acyclic scalar expression evaluated independently at every point of a space.
///
/// # Assumptions
///
/// Every [`ExprId`] referenced by a node is strictly smaller than that node's index in `nodes`,
/// and `root` is a valid index into `nodes`.
///
/// # Guarantees
///
/// Evaluating `nodes` in order produces the root result at `root` with zero cyclic dependencies.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ExprTree {
    /// Topologically ordered expression nodes (Position Usage and Arrival Usage).
    pub nodes: Vec<ExprNode>,
    /// Index of the output node in `nodes`.
    pub root: ExprId,
}

impl ExprTree {
    /// Start an [`ExprBuilder`] to assemble a valid [`ExprTree`].
    pub fn builder() -> ExprBuilder {
        ExprBuilder::new()
    }

    /// Identity expression returning input `0` unchanged.
    pub fn identity() -> Self {
        let mut b = Self::builder();
        let x = b.input(0);
        b.finish(x)
    }

    /// Constant expression returning `value`.
    pub fn constant(value: f32) -> Self {
        let mut b = Self::builder();
        let c = b.constant(value);
        b.finish(c)
    }

    /// `input[0] + input[1]`.
    pub fn add() -> Self {
        let mut b = Self::builder();
        let (x, y) = (b.input(0), b.input(1));
        let out = b.add(x, y);
        b.finish(out)
    }

    /// `input[0] * input[1]`.
    pub fn mul() -> Self {
        let mut b = Self::builder();
        let (x, y) = (b.input(0), b.input(1));
        let out = b.mul(x, y);
        b.finish(out)
    }

    /// `input[0] * input[0]`.
    pub fn square() -> Self {
        let mut b = Self::builder();
        let x = b.input(0);
        let out = b.mul(x, x);
        b.finish(out)
    }

    /// Whether `nodes` is non-empty, `root` is in bounds, and every operand precedes its user.
    pub fn is_valid(&self) -> bool {
        if self.nodes.is_empty() || usize::from(self.root.0) >= self.nodes.len() {
            return false;
        }
        self.nodes
            .iter()
            .enumerate()
            .all(|(index, node)| node_references_precede(node, index))
    }

    /// Whether any [`ExprNode::Restrict`] in `self` references `input`.
    pub fn restricts_input(&self, input: ExprInput) -> bool {
        self.nodes.iter().any(|node| {
            matches!(
                node,
                ExprNode::Restrict { input: slot, .. } if *slot == input
            )
        })
    }

    /// Compose `self` after `producer`, replacing every [`ExprNode::Input`] matching `input`
    /// with `producer`'s root while shifting `producer`'s input indices by `input_offset`.
    ///
    /// # Assumptions
    ///
    /// - `self` and `producer` satisfy [`ExprTree::is_valid`].
    /// - `self.restricts_input(input)` is `false`.
    /// - Combined node count fits in `u16`.
    ///
    /// # Guarantees
    ///
    /// Returns a valid [`ExprTree`] whose evaluation equals evaluating `producer` first and
    /// substituting its output for `input` in `self`.
    ///
    /// # Panics
    ///
    /// Panics if `self.restricts_input(input)` is `true` or `self` is invalid.
    pub fn inline_input(&self, input: ExprInput, producer: &Self, input_offset: u16) -> Self {
        assert!(
            !self.restricts_input(input),
            "cannot inline into a restricted expression input"
        );
        let mut nodes: Vec<ExprNode> = producer
            .nodes
            .iter()
            .map(|node| shift_node_inputs(node, input_offset))
            .collect();
        let prod_root = producer.root;
        let mut mapping = Vec::with_capacity(self.nodes.len());
        for node in &self.nodes {
            let mapped_id = inline_one_node(node, input, prod_root, &mapping, &mut nodes);
            mapping.push(mapped_id);
        }
        let root = mapping[usize::from(self.root.0)];
        Self { nodes, root }
    }

    /// Remap every [`ExprNode::Input`] and [`ExprNode::Restrict`] index through `table`.
    ///
    /// # Assumptions
    ///
    /// `table` covers every input index referenced by `self`.
    ///
    /// # Guarantees
    ///
    /// Preserves node topology and replaces each input index `i` with `table[i]`.
    ///
    /// # Panics
    ///
    /// Panics if an input index in `self` is out of bounds for `table`.
    pub fn remap_inputs(&self, table: &[u16]) -> Self {
        let nodes = self
            .nodes
            .iter()
            .map(|node| remap_node_input(node, table))
            .collect();
        Self {
            nodes,
            root: self.root,
        }
    }

    /// Shift every [`ExprNode::Scalar`] index by `scalar_offset`.
    ///
    /// # Assumptions
    ///
    /// Every shifted scalar index fits in `u16`.
    ///
    /// # Guarantees
    ///
    /// Preserves every non-scalar node and shifts each `ScalarId(s)` to `ScalarId(s + scalar_offset)`.
    pub fn shift_scalars(&self, scalar_offset: u16) -> Self {
        let nodes = self
            .nodes
            .iter()
            .map(|node| shift_node_scalar(node, scalar_offset))
            .collect();
        Self {
            nodes,
            root: self.root,
        }
    }

    /// Evaluate this expression tree in `f64` on the host.
    ///
    /// # Assumptions
    ///
    /// - `self.is_valid()` holds.
    /// - `inputs` covers every [`ExprInput`] referenced by `self`.
    /// - `scalars` covers every [`ScalarId`] referenced by `self`.
    ///
    /// # Guarantees
    ///
    /// Evaluates every node once in topological order and returns the root value.
    ///
    /// # Panics
    ///
    /// Panics if `self` is invalid or `inputs`/`scalars` is shorter than a referenced index.
    pub fn eval_f64(
        &self,
        inputs: &[f64],
        restricted: &dyn Fn(ExprInput, Dimension, u32) -> f64,
        coords: &dyn Fn(Dimension) -> usize,
        scalars: &[f64],
    ) -> f64 {
        let mut values = Vec::with_capacity(self.nodes.len());
        for node in &self.nodes {
            let val = eval_node_f64(node, &values, inputs, restricted, coords, scalars);
            values.push(val);
        }
        values[usize::from(self.root.0)]
    }
}

/// Incremental builder for constructing valid, topologically ordered [`ExprTree`]s.
///
/// # Assumptions
///
/// Every [`ExprId`] passed to a builder method was returned by the same [`ExprBuilder`] instance,
/// and total pushed nodes do not exceed `u16::MAX`.
///
/// # Guarantees
///
/// Every [`ExprTree`] produced by [`ExprBuilder::finish`] satisfies [`ExprTree::is_valid`].
#[derive(Debug, Default, Clone)]
pub struct ExprBuilder {
    /// Nodes accumulated in topological order (Arrival Usage).
    nodes: Vec<ExprNode>,
}

impl ExprBuilder {
    /// Create an empty builder.
    pub fn new() -> Self {
        Self { nodes: Vec::new() }
    }

    /// Reference input operand `slot`.
    pub fn input(&mut self, slot: impl Into<ExprInput>) -> ExprId {
        self.push(ExprNode::Input(slot.into()))
    }

    /// Reference input operand `slot` restricted to `index` along role `dimension`.
    pub fn restrict(
        &mut self,
        slot: impl Into<ExprInput>,
        dimension: Dimension,
        index: u32,
    ) -> ExprId {
        self.push(ExprNode::Restrict {
            input: slot.into(),
            dimension,
            index,
        })
    }

    /// Reference the current coordinate along `dimension`.
    pub fn coord(&mut self, dimension: Dimension) -> ExprId {
        self.push(ExprNode::Coord(dimension))
    }

    /// Reference runtime scalar parameter `id`.
    pub fn scalar(&mut self, id: impl Into<ScalarId>) -> ExprId {
        self.push(ExprNode::Scalar(id.into()))
    }

    /// Push a compile-time `f32` constant.
    pub fn constant(&mut self, value: f32) -> ExprId {
        self.push(ExprNode::ConstantBits(value.to_bits()))
    }

    /// Apply unary operation `op` to `operand`.
    pub fn unary(&mut self, op: UnaryOp, operand: ExprId) -> ExprId {
        self.push(ExprNode::Unary { op, operand })
    }

    /// Apply binary operation `op` to `(lhs, rhs)`.
    pub fn binary(&mut self, op: BinaryOp, lhs: ExprId, rhs: ExprId) -> ExprId {
        self.push(ExprNode::Binary { op, lhs, rhs })
    }

    /// Conditional selection (`if cond != 0.0 { then_val } else { else_val }`).
    pub fn select(&mut self, cond: ExprId, then_val: ExprId, else_val: ExprId) -> ExprId {
        self.push(ExprNode::Select {
            cond,
            then_val,
            else_val,
        })
    }

    /// Cast `operand` to `to`.
    pub fn cast(&mut self, operand: ExprId, to: ElemType) -> ExprId {
        self.push(ExprNode::Cast { operand, to })
    }

    pub fn neg(&mut self, x: ExprId) -> ExprId {
        self.unary(UnaryOp::Neg, x)
    }

    pub fn abs(&mut self, x: ExprId) -> ExprId {
        self.unary(UnaryOp::Abs, x)
    }

    pub fn exp(&mut self, x: ExprId) -> ExprId {
        self.unary(UnaryOp::Exp, x)
    }

    pub fn exp2(&mut self, x: ExprId) -> ExprId {
        self.unary(UnaryOp::Exp2, x)
    }

    pub fn ln(&mut self, x: ExprId) -> ExprId {
        self.unary(UnaryOp::Ln, x)
    }

    pub fn sqrt(&mut self, x: ExprId) -> ExprId {
        self.unary(UnaryOp::Sqrt, x)
    }

    pub fn rsqrt(&mut self, x: ExprId) -> ExprId {
        self.unary(UnaryOp::Rsqrt, x)
    }

    pub fn tanh(&mut self, x: ExprId) -> ExprId {
        self.unary(UnaryOp::Tanh, x)
    }

    pub fn relu(&mut self, x: ExprId) -> ExprId {
        self.unary(UnaryOp::Relu, x)
    }

    pub fn silu(&mut self, x: ExprId) -> ExprId {
        self.unary(UnaryOp::Silu, x)
    }

    pub fn recip(&mut self, x: ExprId) -> ExprId {
        self.unary(UnaryOp::Recip, x)
    }

    pub fn round(&mut self, x: ExprId) -> ExprId {
        self.unary(UnaryOp::Round, x)
    }

    pub fn add(&mut self, lhs: ExprId, rhs: ExprId) -> ExprId {
        self.binary(BinaryOp::Add, lhs, rhs)
    }

    pub fn sub(&mut self, lhs: ExprId, rhs: ExprId) -> ExprId {
        self.binary(BinaryOp::Sub, lhs, rhs)
    }

    pub fn mul(&mut self, lhs: ExprId, rhs: ExprId) -> ExprId {
        self.binary(BinaryOp::Mul, lhs, rhs)
    }

    pub fn div(&mut self, lhs: ExprId, rhs: ExprId) -> ExprId {
        self.binary(BinaryOp::Div, lhs, rhs)
    }

    pub fn max(&mut self, lhs: ExprId, rhs: ExprId) -> ExprId {
        self.binary(BinaryOp::Max, lhs, rhs)
    }

    pub fn min(&mut self, lhs: ExprId, rhs: ExprId) -> ExprId {
        self.binary(BinaryOp::Min, lhs, rhs)
    }

    pub fn gt(&mut self, lhs: ExprId, rhs: ExprId) -> ExprId {
        self.binary(BinaryOp::Gt, lhs, rhs)
    }

    pub fn ge(&mut self, lhs: ExprId, rhs: ExprId) -> ExprId {
        self.binary(BinaryOp::Ge, lhs, rhs)
    }

    pub fn lt(&mut self, lhs: ExprId, rhs: ExprId) -> ExprId {
        self.binary(BinaryOp::Lt, lhs, rhs)
    }

    pub fn le(&mut self, lhs: ExprId, rhs: ExprId) -> ExprId {
        self.binary(BinaryOp::Le, lhs, rhs)
    }

    pub fn eq(&mut self, lhs: ExprId, rhs: ExprId) -> ExprId {
        self.binary(BinaryOp::Eq, lhs, rhs)
    }

    /// Finalize the builder with `root` as the expression output.
    ///
    /// # Panics
    ///
    /// Panics if `root` does not belong to this builder.
    pub fn finish(self, root: ExprId) -> ExprTree {
        assert!(
            usize::from(root.0) < self.nodes.len(),
            "expression root out of bounds"
        );
        ExprTree {
            nodes: self.nodes,
            root,
        }
    }
}

impl ExprBuilder {
    fn push(&mut self, node: ExprNode) -> ExprId {
        let id = ExprId(u16::try_from(self.nodes.len()).expect("expression exceeds u16::MAX nodes"));
        self.nodes.push(node);
        id
    }
}

/// Associative algebra used by a reduction, scan, or scatter node.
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

impl From<Monoid> for ReductionAlgebra {
    fn from(monoid: Monoid) -> Self {
        Self::Scalar(monoid)
    }
}

fn node_references_precede(node: &ExprNode, index: usize) -> bool {
    match *node {
        ExprNode::Input(_)
        | ExprNode::Restrict { .. }
        | ExprNode::Coord(_)
        | ExprNode::Scalar(_)
        | ExprNode::ConstantBits(_) => true,
        ExprNode::Unary { operand, .. } | ExprNode::Cast { operand, .. } => {
            usize::from(operand.0) < index
        }
        ExprNode::Binary { lhs, rhs, .. } => {
            usize::from(lhs.0) < index && usize::from(rhs.0) < index
        }
        ExprNode::Select {
            cond,
            then_val,
            else_val,
        } => {
            usize::from(cond.0) < index
                && usize::from(then_val.0) < index
                && usize::from(else_val.0) < index
        }
    }
}

fn inline_one_node(
    node: &ExprNode,
    input: ExprInput,
    prod_root: ExprId,
    mapping: &[ExprId],
    nodes: &mut Vec<ExprNode>,
) -> ExprId {
    if matches!(*node, ExprNode::Input(slot) if slot == input) {
        return prod_root;
    }
    let mapped = remap_with_table(node, mapping);
    let id = ExprId(u16::try_from(nodes.len()).expect("inlined expression exceeds u16::MAX nodes"));
    nodes.push(mapped);
    id
}

fn remap_node_input(node: &ExprNode, table: &[u16]) -> ExprNode {
    match *node {
        ExprNode::Input(ExprInput(i)) => ExprNode::Input(ExprInput(table[usize::from(i)])),
        ExprNode::Restrict {
            input: ExprInput(i),
            dimension,
            index,
        } => ExprNode::Restrict {
            input: ExprInput(table[usize::from(i)]),
            dimension,
            index,
        },
        ref other => other.clone(),
    }
}

fn shift_node_inputs(node: &ExprNode, input_offset: u16) -> ExprNode {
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
        ref other => other.clone(),
    }
}

fn shift_node_scalar(node: &ExprNode, scalar_offset: u16) -> ExprNode {
    match *node {
        ExprNode::Scalar(ScalarId(id)) => ExprNode::Scalar(ScalarId(id + scalar_offset)),
        ref other => other.clone(),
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

fn eval_node_f64(
    node: &ExprNode,
    values: &[f64],
    inputs: &[f64],
    restricted: &dyn Fn(ExprInput, Dimension, u32) -> f64,
    coords: &dyn Fn(Dimension) -> usize,
    scalars: &[f64],
) -> f64 {
    match *node {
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
        } => select_f64(
            values[usize::from(cond.0)],
            values[usize::from(then_val.0)],
            values[usize::from(else_val.0)],
        ),
        ExprNode::Cast { operand, to } => cast_f64(values[usize::from(operand.0)], to),
    }
}

fn select_f64(cond: f64, then_val: f64, else_val: f64) -> f64 {
    if cond != 0.0 {
        then_val
    } else {
        else_val
    }
}

fn eval_silu_f64(x: f64) -> f64 {
    const SILU_UNDERFLOW_THRESHOLD: f64 = -88.7;
    if x < SILU_UNDERFLOW_THRESHOLD {
        0.0
    } else {
        x / (1.0 + (-x).exp())
    }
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
        UnaryOp::Silu => eval_silu_f64(x),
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
        BinaryOp::Max => a.max(b),
        BinaryOp::Min => a.min(b),
        BinaryOp::Gt => f64::from(u8::from(a > b)),
        BinaryOp::Ge => f64::from(u8::from(a >= b)),
        BinaryOp::Lt => f64::from(u8::from(a < b)),
        BinaryOp::Le => f64::from(u8::from(a <= b)),
        BinaryOp::Eq => f64::from(u8::from(a == b)),
    }
}

fn cast_f64(x: f64, to: ElemType) -> f64 {
    match to {
        ElemType::Float(FloatKind::F32 | FloatKind::TF32) => f64::from(x as f32),
        ElemType::Float(FloatKind::F16) => f64::from(half::f16::from_f64(x).to_f32()),
        ElemType::Float(FloatKind::BF16) => f64::from(half::bf16::from_f64(x).to_f32()),
        ElemType::Int(IntKind::I8) => f64::from(x as i8),
        ElemType::Int(IntKind::I16) => f64::from(x as i16),
        ElemType::Int(IntKind::I32) => f64::from(x as i32),
        ElemType::Int(IntKind::I64) => (x as i64) as f64,
        ElemType::UInt(UIntKind::U8) => f64::from(x as u8),
        ElemType::UInt(UIntKind::U16) => f64::from(x as u16),
        ElemType::UInt(UIntKind::U32) => f64::from(x as u32),
        ElemType::UInt(UIntKind::U64) => (x as u64) as f64,
        _ => x,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builder_constructs_valid_compound_expression() {
        let mut b = ExprTree::builder();
        let x = b.input(0);
        let y = b.input(1);
        let s = b.silu(x);
        let out = b.mul(s, y);
        let tree = b.finish(out);
        assert!(tree.is_valid());
        let val = tree.eval_f64(&[2.0, 3.0], &|_, _, _| 0.0, &|_| 0, &[]);
        let expected = (2.0 / (1.0 + (-2.0f64).exp())) * 3.0;
        assert!((val - expected).abs() < 1e-12);
    }

    #[test]
    fn inline_input_composes_two_maps() {
        let composed = ExprTree::add().inline_input(ExprInput(0), &ExprTree::square(), 2);
        assert!(composed.is_valid());
        let out = composed.eval_f64(&[0.0, 5.0, 3.0], &|_, _, _| 0.0, &|_| 0, &[]);
        assert!((out - 14.0).abs() < 1e-12);
    }

    #[test]
    fn remap_inputs_updates_input_and_restrict() {
        let role = Dimension(7);
        let mut b = ExprTree::builder();
        let a = b.restrict(0, role, 0);
        let c = b.input(1);
        let out = b.add(a, c);
        let tree = b.finish(out).remap_inputs(&[2, 0]);
        assert!(tree.restricts_input(ExprInput(2)));
        assert!(!tree.restricts_input(ExprInput(0)));
        let val = tree.eval_f64(
            &[10.0, 20.0, 30.0],
            &|slot, dim, idx| if slot == ExprInput(2) && dim == role && idx == 0 { 5.0 } else { 0.0 },
            &|_| 0,
            &[],
        );
        assert!((val - 15.0).abs() < 1e-12);
    }

    #[test]
    fn shift_scalars_offsets_scalar_ids() {
        let mut b = ExprTree::builder();
        let s = b.scalar(0);
        let tree = b.finish(s).shift_scalars(2);
        let val = tree.eval_f64(&[], &|_, _, _| 0.0, &|_| 0, &[1.0, 2.0, 7.5]);
        assert!((val - 7.5).abs() < 1e-12);
    }

    #[test]
    fn eval_handles_cast_select_coord_and_silu_underflow() {
        let dim = Dimension(0);
        let mut b = ExprTree::builder();
        let c = b.coord(dim);
        let two = b.constant(2.0);
        let cond = b.gt(c, two);
        let three_seven = b.constant(3.7);
        let truncated = b.cast(three_seven, ElemType::Int(IntKind::I32));
        let neg_hundred = b.constant(-100.0);
        let underflow = b.silu(neg_hundred);
        let out = b.select(cond, truncated, underflow);
        let tree = b.finish(out);
        assert_eq!(tree.eval_f64(&[], &|_, _, _| 0.0, &|_| 3, &[]), 3.0);
        assert_eq!(tree.eval_f64(&[], &|_, _, _| 0.0, &|_| 1, &[]), 0.0);
    }

    #[test]
    fn is_valid_rejects_empty_and_out_of_order_references() {
        let empty = ExprTree {
            nodes: Vec::new(),
            root: ExprId(0),
        };
        assert!(!empty.is_valid());

        let oob_root = ExprTree {
            nodes: vec![ExprNode::Input(ExprInput(0))],
            root: ExprId(1),
        };
        assert!(!oob_root.is_valid());

        let self_ref = ExprTree {
            nodes: vec![ExprNode::Unary {
                op: UnaryOp::Neg,
                operand: ExprId(0),
            }],
            root: ExprId(0),
        };
        assert!(!self_ref.is_valid());

        let bad_select = ExprTree {
            nodes: vec![
                ExprNode::Input(ExprInput(0)),
                ExprNode::Select {
                    cond: ExprId(0),
                    then_val: ExprId(0),
                    else_val: ExprId(1),
                },
            ],
            root: ExprId(1),
        };
        assert!(!bad_select.is_valid());
    }
}
