use cubecl::tile::Dimension;

/// Maximum number of flattened input views a [`MapProgram`] may read.
pub const MAX_MAP_INPUT_COUNT: usize = 8;

/// Maximum number of distinct tile operands a [`MapProgram`] may index across its input slots.
pub const MAX_MAP_TILE_OPERAND_COUNT: usize = 6;

/// Maximum number of runtime `f32` scalars a [`MapProgram`] may read.
pub const MAX_MAP_SCALAR_COUNT: usize = 8;

/// Maximum number of pointwise bytecode steps a [`MapProgram`] may execute.
pub const MAX_MAP_STEP_COUNT: usize = 16;

/// One flattened input view read by a [`MapProgram`], optionally restricted along one role
/// dimension before flattening.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MapInputView {
    /// Index of the input tile operand in the microkernel's input slots
    /// (`0..MAX_MAP_TILE_OPERAND_COUNT`).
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
    /// Reads the runtime `f32` scalar at the given index (`0..MAX_MAP_SCALAR_COUNT`), broadcast
    /// across all lanes.
    Scalar(u8),
    /// Unused slot for nullary or unary operations.
    Unused,
}

/// Pointwise arithmetic, activation, or constant operation evaluated in `f32` by one [`MapStep`].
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
    /// Elementwise negation (`-lhs`).
    Neg,
    /// Elementwise absolute value (`|lhs|`).
    Abs,
    /// Elementwise natural exponential (`e^lhs`).
    Exp,
    /// Elementwise natural logarithm (`ln(lhs)`).
    Log,
    /// Elementwise base-2 logarithm (`log2(lhs)`).
    Log2,
    /// Elementwise square root (`sqrt(lhs)`).
    Sqrt,
    /// Elementwise reciprocal square root (`1 / sqrt(lhs)`).
    Rsqrt,
    /// Elementwise reciprocal (`1 / lhs`).
    Recip,
    /// Elementwise hyperbolic tangent (`tanh(lhs)`).
    Tanh,
    /// Elementwise logistic sigmoid (`1 / (1 + e^-lhs)`) with underflow guard.
    Sigmoid,
    /// Elementwise minimum (`min(lhs, rhs)`).
    Min,
    /// Elementwise maximum (`max(lhs, rhs)`).
    Max,
    /// Compile-time `f32` constant materialized from its IEEE 754 bit pattern.
    ConstF32(u32),
}

impl MapStepOp {
    /// Elementary floating-point operations executed per scalar element by this step.
    pub const fn operation_count(self) -> usize {
        match self {
            Self::Identity | Self::Zero | Self::ConstF32(_) => 0,
            Self::Add
            | Self::Sub
            | Self::Mul
            | Self::Div
            | Self::Exp2
            | Self::Neg
            | Self::Abs
            | Self::Exp
            | Self::Log
            | Self::Log2
            | Self::Sqrt
            | Self::Rsqrt
            | Self::Recip
            | Self::Tanh
            | Self::Min
            | Self::Max => 1,
            Self::RsqrtEps | Self::ReluMul => 2,
            Self::Silu | Self::Sigmoid => 4,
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
/// - `scalar_count <= MAX_MAP_SCALAR_COUNT`.
/// - `usize::from(output_step_index) < step_count`.
/// - Every `MapOperand::Input(i)` satisfies `usize::from(i) < input_count`.
/// - Every `MapOperand::Step(s)` in `steps[k]` satisfies `usize::from(s) < k`.
/// - Every `MapOperand::Scalar(s)` satisfies `usize::from(s) < scalar_count`.
/// - Every active `inputs[i].operand_index` lies in `0..MAX_MAP_TILE_OPERAND_COUNT` and names a
///   present input tile of the launch.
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
    /// Number of runtime `f32` scalars consumed via [`MapOperand::Scalar`].
    pub scalar_count: usize,
}

impl MapProgram {
    /// Returns `true` when every index, count, and SSA reference in `self` satisfies
    /// [`MapProgram`]'s `# Assumptions`.
    pub fn has_valid_bounds(&self) -> bool {
        if self.input_count > MAX_MAP_INPUT_COUNT
            || !(1..=MAX_MAP_STEP_COUNT).contains(&self.step_count)
            || self.scalar_count > MAX_MAP_SCALAR_COUNT
            || usize::from(self.output_step_index) >= self.step_count
        {
            return false;
        }
        let views_ok = self.inputs[..self.input_count]
            .iter()
            .all(|view| usize::from(view.operand_index) < MAX_MAP_TILE_OPERAND_COUNT);
        let steps_ok = self.steps[..self.step_count]
            .iter()
            .enumerate()
            .all(|(k, step)| {
                operand_in_bounds(step.lhs, self.input_count, k, self.scalar_count)
                    && operand_in_bounds(step.rhs, self.input_count, k, self.scalar_count)
            });
        views_ok && steps_ok
    }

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

    /// Number of distinct input tile slots addressed by active input views
    /// (`0..=MAX_MAP_TILE_OPERAND_COUNT`).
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

fn operand_in_bounds(
    operand: MapOperand,
    input_count: usize,
    step_index: usize,
    scalar_count: usize,
) -> bool {
    match operand {
        MapOperand::Input(i) => usize::from(i) < input_count,
        MapOperand::Step(s) => usize::from(s) < step_index,
        MapOperand::Scalar(s) => usize::from(s) < scalar_count,
        MapOperand::Unused => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const H: Dimension = Dimension(0);

    fn swiglu_program() -> MapProgram {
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
        MapProgram {
            input_count: 2,
            inputs,
            step_count: 2,
            steps,
            output_step_index: 1,
            scalar_count: 0,
        }
    }

    #[test]
    fn swiglu_program_counts_five_ops_and_one_operand() {
        let program = swiglu_program();
        assert!(program.has_valid_bounds());
        assert_eq!(program.operation_count(), 5);
        assert_eq!(program.distinct_operand_count(), 1);
    }

    #[test]
    fn step_op_operation_counts_cover_new_variants() {
        assert_eq!(MapStepOp::ConstF32(0.5f32.to_bits()).operation_count(), 0);
        assert_eq!(MapStepOp::Sigmoid.operation_count(), 4);
        for op in [
            MapStepOp::Neg,
            MapStepOp::Abs,
            MapStepOp::Exp,
            MapStepOp::Log,
            MapStepOp::Log2,
            MapStepOp::Sqrt,
            MapStepOp::Rsqrt,
            MapStepOp::Recip,
            MapStepOp::Tanh,
            MapStepOp::Min,
            MapStepOp::Max,
        ] {
            assert_eq!(op.operation_count(), 1);
        }
    }

    #[test]
    fn has_valid_bounds_rejects_out_of_range_counts_and_operands() {
        let base = swiglu_program();

        assert!(
            !(MapProgram {
                input_count: MAX_MAP_INPUT_COUNT + 1,
                ..base
            })
            .has_valid_bounds()
        );
        assert!(
            !(MapProgram {
                step_count: 0,
                ..base
            })
            .has_valid_bounds()
        );
        assert!(
            !(MapProgram {
                step_count: MAX_MAP_STEP_COUNT + 1,
                ..base
            })
            .has_valid_bounds()
        );
        assert!(
            !(MapProgram {
                scalar_count: MAX_MAP_SCALAR_COUNT + 1,
                ..base
            })
            .has_valid_bounds()
        );
        assert!(
            !(MapProgram {
                output_step_index: 2,
                ..base
            })
            .has_valid_bounds()
        );

        let mut bad_operand_idx = base;
        bad_operand_idx.inputs[0].operand_index = MAX_MAP_TILE_OPERAND_COUNT as u8;
        assert!(!bad_operand_idx.has_valid_bounds());

        let mut bad_input_ref = base;
        bad_input_ref.steps[0].lhs = MapOperand::Input(2);
        assert!(!bad_input_ref.has_valid_bounds());

        let mut bad_step_ref = base;
        bad_step_ref.steps[0].lhs = MapOperand::Step(0);
        assert!(!bad_step_ref.has_valid_bounds());

        let mut bad_scalar_ref = base;
        bad_scalar_ref.steps[0].lhs = MapOperand::Scalar(0);
        assert!(!bad_scalar_ref.has_valid_bounds());

        bad_scalar_ref.scalar_count = 1;
        assert!(bad_scalar_ref.has_valid_bounds());
    }
}
