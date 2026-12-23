use cubecl::tile::Dimension;

/// Maximum number of flattened input views a [`MapProgram`] may read.
pub const MAX_MAP_INPUT_COUNT: usize = 4;

/// Maximum number of pointwise bytecode steps a [`MapProgram`] may execute.
pub const MAX_MAP_STEP_COUNT: usize = 8;

/// One flattened input view read by a [`MapProgram`], optionally restricted along one role
/// dimension before flattening.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MapInputView {
    /// Index of the input tile operand in the microkernel's input slots (`0..MAX_MAP_INPUT_COUNT`).
    pub operand_index: u8,
    /// Optional `(dimension, index)` role restriction applied prior to flattening.
    pub restricted_dim: Option<(Dimension, usize)>,
}

impl MapInputView {
    /// Placeholder descriptor filling inactive slots past `MapProgram::input_count`.
    pub const UNUSED: Self = Self {
        operand_index: 0,
        restricted_dim: None,
    };
}

/// Source value consumed by one [`MapStep`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MapOperand {
    /// Reads the flattened input view at the given index.
    Input(u8),
    /// Reads the `f32` register produced by an earlier step at the given index.
    Step(u8),
    /// Reads the optional runtime `f32` scalar broadcast across all lanes.
    Scalar0,
    /// Unused slot for nullary or unary operations.
    Unused,
}

/// Pointwise arithmetic or activation operation evaluated in `f32` by one [`MapStep`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MapStepOp {
    /// Passes `lhs` through unchanged.
    Identity,
    /// Elementwise `lhs + rhs`.
    Add,
    /// Elementwise `lhs - rhs`.
    Sub,
    /// Elementwise `lhs * rhs`.
    Mul,
    /// Elementwise `lhs / rhs`.
    Div,
    /// Elementwise reciprocal square root with additive epsilon (`1 / sqrt(lhs + rhs)`).
    RsqrtEps,
    /// Elementwise `lhs * sigmoid(lhs)` with underflow guard.
    Silu,
    /// Elementwise base-2 exponential (`2^lhs`).
    Exp2,
    /// Elementwise `max(lhs, 0) * rhs`.
    ReluMul,
    /// Constant zero vector.
    Zero,
}

impl MapStepOp {
    /// Elementary floating-point operations executed per scalar element by this step.
    pub const fn operation_count(self) -> usize {
        match self {
            Self::Identity | Self::Zero => 0,
            Self::Add | Self::Sub | Self::Mul | Self::Div | Self::Exp2 => 1,
            Self::RsqrtEps | Self::ReluMul => 2,
            Self::Silu => 4,
        }
    }
}

/// One bytecode instruction in a [`MapProgram`], computing `op(lhs, rhs)` into an `f32` SSA
/// register.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MapStep {
    /// Pointwise operation to evaluate.
    pub op: MapStepOp,
    /// First source operand, or [`MapOperand::Unused`] for nullary operations.
    pub lhs: MapOperand,
    /// Second source operand, or [`MapOperand::Unused`] for nullary or unary operations.
    pub rhs: MapOperand,
}

impl MapStep {
    /// Placeholder instruction filling inactive slots past `MapProgram::step_count`.
    pub const UNUSED: Self = Self {
        op: MapStepOp::Zero,
        lhs: MapOperand::Unused,
        rhs: MapOperand::Unused,
    };
}

/// Fixed-capacity compile-time bytecode executed elementwise by a map microkernel.
///
/// Stored inline with `Copy` semantics so blueprints incur no heap allocations.
///
/// # Assumptions
///
/// - `input_count <= MAX_MAP_INPUT_COUNT` and `step_count` lies in `1..=MAX_MAP_STEP_COUNT`.
/// - `usize::from(output_step_index) < step_count`.
/// - Every `MapOperand::Input(i)` satisfies `usize::from(i) < input_count`.
/// - Every `MapOperand::Step(s)` in `steps[k]` satisfies `usize::from(s) < k`.
/// - Every active `inputs[i].operand_index` lies in `0..MAX_MAP_INPUT_COUNT` and names a present
///   input tile of the launch.
/// - `has_scalar_input` is true if and only if at least one active step reads
///   [`MapOperand::Scalar0`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MapProgram {
    /// Number of active flattened input views in [`inputs`](Self::inputs).
    pub input_count: usize,
    /// Flattened input view descriptors; entries `0..input_count` are active.
    pub inputs: [MapInputView; MAX_MAP_INPUT_COUNT],
    /// Number of active instructions in [`steps`](Self::steps).
    pub step_count: usize,
    /// Ordered bytecode instructions; entries `0..step_count` are active.
    pub steps: [MapStep; MAX_MAP_STEP_COUNT],
    /// Index of the step whose `f32` result is rounded once and written to the output.
    pub output_step_index: u8,
    /// Whether any active step consumes [`MapOperand::Scalar0`].
    pub has_scalar_input: bool,
}

impl MapProgram {
    /// Total elementary floating-point operations executed per output element across all active
    /// steps.
    ///
    /// # Panics
    ///
    /// Panics if `self.step_count > MAX_MAP_STEP_COUNT`, violating [`MapProgram`]'s Assumption.
    pub fn operation_count(&self) -> usize {
        self.steps[..self.step_count]
            .iter()
            .fold(0usize, |acc, step| acc + step.op.operation_count())
    }

    /// Number of distinct input tile slots addressed by active input views (`0..=MAX_MAP_INPUT_COUNT`).
    ///
    /// # Panics
    ///
    /// Panics if `self.input_count > MAX_MAP_INPUT_COUNT`, violating [`MapProgram`]'s Assumption.
    pub fn distinct_operand_count(&self) -> usize {
        self.inputs[..self.input_count]
            .iter()
            .map(|view| usize::from(view.operand_index) + 1)
            .max()
            .unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const H: Dimension = Dimension(0);

    #[test]
    fn swiglu_program_counts_five_ops_and_one_operand() {
        let mut inputs = [MapInputView::UNUSED; MAX_MAP_INPUT_COUNT];
        inputs[0] = MapInputView {
            operand_index: 0,
            restricted_dim: Some((H, 0)),
        };
        inputs[1] = MapInputView {
            operand_index: 0,
            restricted_dim: Some((H, 1)),
        };
        let mut steps = [MapStep::UNUSED; MAX_MAP_STEP_COUNT];
        steps[0] = MapStep {
            op: MapStepOp::Silu,
            lhs: MapOperand::Input(0),
            rhs: MapOperand::Unused,
        };
        steps[1] = MapStep {
            op: MapStepOp::Mul,
            lhs: MapOperand::Step(0),
            rhs: MapOperand::Input(1),
        };
        let program = MapProgram {
            input_count: 2,
            inputs,
            step_count: 2,
            steps,
            output_step_index: 1,
            has_scalar_input: false,
        };
        assert_eq!(program.operation_count(), 5);
        assert_eq!(program.distinct_operand_count(), 1);
    }
}
