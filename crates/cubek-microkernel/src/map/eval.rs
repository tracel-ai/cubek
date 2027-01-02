use crate::map::{MapOperand, MapProgram, MapStep, MapStepOp};
use cubecl::{self as cubecl, cube, prelude::*};

/// Input threshold below which `(-x).exp()` overflows `f32` to `+Inf`, so `silu(x) = 0.0`.
const SILU_UNDERFLOW_GATE: f32 = -88.7f32;

/// Evaluates `program` over `loaded` `f32` vectors and optional `scalar0` using
/// `Sequence<Vector<f32, N>>` SSA slots, returning the output step in `f32`.
///
/// # Assumptions
///
/// - `loaded` holds at least `program.input_count` vectors matching `program`'s input slots.
/// - `scalar0` is `ComptimeOption::Some` if and only if `program.has_scalar_input` is true.
///
/// # Guarantees
///
/// - Evaluates every active step in order in `f32` with no intermediate rounding to narrower
///   storage types.
#[cube]
pub fn eval_program_f32<N: Size>(
    loaded: &Sequence<Vector<f32, N>>,
    scalar0: ComptimeOption<f32>,
    #[comptime] program: MapProgram,
) -> Vector<f32, N> {
    let mut results = Sequence::<Vector<f32, N>>::new();
    #[allow(
        clippy::needless_range_loop,
        reason = "CubeCL #[unroll] loops require an integer range"
    )]
    #[unroll]
    for step_idx in 0..program.step_count {
        let step = comptime!(program.steps[step_idx]);
        results.push(eval_step::<N>(loaded, &results, scalar0, step));
    }
    *results.index(comptime!(program.output_step_index as usize))
}

/// Evaluates `program` over `loaded` `f32` vectors and optional `scalar0` using
/// `Sequence<Vector<f32, N>>` SSA slots, optionally capturing one intermediate step rounded to
/// `Vector<E, N>` and feeding its widened value to subsequent steps.
///
/// # Assumptions
///
/// - `loaded` holds at least `program.input_count` vectors matching `program`'s input slots.
/// - `scalar0` is `ComptimeOption::Some` if and only if `program.has_scalar_input` is true.
/// - When `held_step_index` is `Some(k)`, `usize::from(k) < program.step_count`.
///
/// # Guarantees
///
/// - Evaluates every active step in order in `f32`.
/// - When `held_step_index` is `Some(k)`, rounds step `k` once into `Vector<E, N>`, returns it
///   as the second tuple element, and stores its widened `Vector<f32, N>` into SSA slot `k` so
///   downstream steps observe the exact held value.
/// - When `held_step_index` is `None`, returns `initial_held` unchanged with no extra casts.
///
/// # Panics
///
/// Panics at kernel expansion if `held_step_index` is `Some(k)` with `usize::from(k) >=
/// program.step_count`, violating `# Assumptions`.
#[cube]
pub fn eval_program_f32_with_hold<E: Float, N: Size>(
    loaded: &Sequence<Vector<f32, N>>,
    initial_held: Vector<E, N>,
    scalar0: ComptimeOption<f32>,
    #[comptime] program: MapProgram,
    #[comptime] held_step_index: Option<u8>,
) -> (Vector<f32, N>, Vector<E, N>) {
    comptime!(assert!(
        held_step_index.is_none_or(|k| usize::from(k) < program.step_count),
        "eval_program_f32_with_hold: held_step_index ({held_step_index:?}) must be < program.step_count ({})",
        program.step_count,
    ));
    let mut results = Sequence::<Vector<f32, N>>::new();
    let mut held = initial_held;
    #[allow(
        clippy::needless_range_loop,
        reason = "CubeCL #[unroll] loops require an integer range"
    )]
    #[unroll]
    for step_idx in 0..program.step_count {
        let step = comptime!(program.steps[step_idx]);
        let value = eval_step::<N>(loaded, &results, scalar0, step);
        let is_held = comptime!(held_step_index == Some(step_idx as u8));
        let (stored, next_held) = capture_held_step::<E, N>(value, held, is_held);
        held = next_held;
        results.push(stored);
    }
    (
        *results.index(comptime!(program.output_step_index as usize)),
        held,
    )
}

#[cube]
fn capture_held_step<E: Float, N: Size>(
    value: Vector<f32, N>,
    current_held: Vector<E, N>,
    #[comptime] is_held: bool,
) -> (Vector<f32, N>, Vector<E, N>) {
    if is_held {
        round_and_widen::<E, N>(value)
    } else {
        (value, current_held)
    }
}

#[cube]
fn round_and_widen<E: Float, N: Size>(value: Vector<f32, N>) -> (Vector<f32, N>, Vector<E, N>) {
    let rounded = Vector::<E, N>::cast_from(value);
    (Vector::<f32, N>::cast_from(rounded), rounded)
}

/// Evaluates `program` over `loaded` `f32` vectors and optional `scalar0` using
/// `Sequence<Vector<f32, N>>` SSA slots and rounds the output step once into `Vector<E, N>`.
///
/// # Assumptions
///
/// - `loaded` holds at least `program.input_count` vectors matching `program`'s input slots.
/// - `scalar0` is `ComptimeOption::Some` if and only if `program.has_scalar_input` is true.
///
/// # Guarantees
///
/// - Evaluates every active step in `f32` and rounds only the final output step into `Vector<E, N>`.
#[cube]
pub fn eval_program<E: Float, N: Size>(
    loaded: &Sequence<Vector<f32, N>>,
    scalar0: ComptimeOption<f32>,
    #[comptime] program: MapProgram,
) -> Vector<E, N> {
    Vector::<E, N>::cast_from(eval_program_f32::<N>(loaded, scalar0, program))
}

/// Evaluates `program` over `(in0, scalar0, in2)` scalar `f32` inputs using `Sequence` SSA slots
/// (unrolled at compile time, no local arrays).
///
/// # Assumptions
///
/// - Every `MapOperand::Input(i)` in `program` satisfies `i < 3`.
/// - `scalar0` is `ComptimeOption::Some` if and only if `program` reads input slot `1` or
///   [`MapOperand::Scalar0`].
///
/// # Guarantees
///
/// - Evaluates every active step in order in `f32` and returns the scalar result of
///   `program.output_step_index`.
#[cube]
pub fn eval_scalar_map(
    in0: f32,
    scalar0: ComptimeOption<f32>,
    in2: f32,
    #[comptime] program: MapProgram,
) -> f32 {
    let mut loaded = Sequence::<Vector<f32, Const<1>>>::new();
    loaded.push(Vector::<f32, Const<1>>::new(in0));
    loaded.push(splat_scalar::<Const<1>>(scalar0));
    loaded.push(Vector::<f32, Const<1>>::new(in2));
    eval_program_f32::<Const<1>>(&loaded, scalar0, program).extract(0usize)
}

/// Casts every lane of `input` to `f32`.
///
/// # Guarantees
///
/// - Lane `i` of the returned vector equals `f32::cast_from(input[i])` for every lane `i < N`.
#[cube]
pub fn cast_to_f32<E: Float, N: Size>(input: Vector<E, N>) -> Vector<f32, N> {
    Vector::<f32, N>::cast_from(input)
}

#[cube]
fn eval_step<N: Size>(
    loaded: &Sequence<Vector<f32, N>>,
    results: &Sequence<Vector<f32, N>>,
    scalar0: ComptimeOption<f32>,
    #[comptime] step: MapStep,
) -> Vector<f32, N> {
    let lhs = read_operand::<N>(loaded, results, scalar0, step.lhs);
    let rhs = read_operand::<N>(loaded, results, scalar0, step.rhs);
    match step.op {
        MapStepOp::Identity => lhs,
        MapStepOp::Add => lhs + rhs,
        MapStepOp::Sub => lhs - rhs,
        MapStepOp::Mul => lhs * rhs,
        MapStepOp::Div => lhs / rhs,
        MapStepOp::RsqrtEps => rsqrt_eps_vec::<N>(lhs, rhs),
        MapStepOp::Silu => silu_vec::<N>(lhs),
        MapStepOp::Exp2 => exp2_vec::<N>(lhs),
        MapStepOp::ReluMul => relu_mul_vec::<N>(lhs, rhs),
        MapStepOp::Zero => Vector::<f32, N>::new(0.0f32),
    }
}

#[cube]
fn read_operand<N: Size>(
    loaded: &Sequence<Vector<f32, N>>,
    results: &Sequence<Vector<f32, N>>,
    scalar0: ComptimeOption<f32>,
    #[comptime] operand: MapOperand,
) -> Vector<f32, N> {
    match operand {
        MapOperand::Input(idx) => *loaded.index(comptime!(idx as usize)),
        MapOperand::Step(idx) => *results.index(comptime!(idx as usize)),
        MapOperand::Scalar0 => splat_scalar::<N>(scalar0),
        MapOperand::Unused => Vector::<f32, N>::new(0.0f32),
    }
}

#[cube]
fn splat_scalar<N: Size>(scalar0: ComptimeOption<f32>) -> Vector<f32, N> {
    Vector::<f32, N>::new(scalar0.unwrap_or(0.0f32))
}

#[cube]
fn rsqrt_eps_vec<N: Size>(lhs: Vector<f32, N>, rhs: Vector<f32, N>) -> Vector<f32, N> {
    let mut out = Vector::<f32, N>::empty();
    #[unroll]
    for element in 0..N::value() {
        out.insert(
            element,
            1.0f32 / (lhs.extract(element) + rhs.extract(element)).sqrt(),
        );
    }
    out
}

#[cube]
fn silu_vec<N: Size>(x: Vector<f32, N>) -> Vector<f32, N> {
    let mut out = Vector::<f32, N>::empty();
    #[unroll]
    for element in 0..N::value() {
        let value = x.extract(element);
        out.insert(
            element,
            select(
                value < SILU_UNDERFLOW_GATE,
                0.0f32,
                value / (1.0f32 + (-value).exp()),
            ),
        );
    }
    out
}

#[cube]
fn exp2_vec<N: Size>(x: Vector<f32, N>) -> Vector<f32, N> {
    let mut out = Vector::<f32, N>::empty();
    #[unroll]
    for element in 0..N::value() {
        out.insert(element, x.extract(element).exp2());
    }
    out
}

#[cube]
fn relu_mul_vec<N: Size>(lhs: Vector<f32, N>, rhs: Vector<f32, N>) -> Vector<f32, N> {
    let mut out = Vector::<f32, N>::empty();
    #[unroll]
    for element in 0..N::value() {
        let gate = lhs.extract(element);
        out.insert(
            element,
            select(gate > 0.0f32, gate, 0.0f32) * rhs.extract(element),
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::map::{MAX_MAP_INPUT_COUNT, MAX_MAP_STEP_COUNT, MapInputView};
    use cubecl::TestRuntime;

    #[cube(harness)]
    fn eval_scalar_harness(in0: f32, in1: f32, in2: f32, #[comptime] program: MapProgram) -> f32 {
        eval_scalar_map(in0, ComptimeOption::new_Some(in1), in2, program)
    }

    #[test]
    fn eval_scalar_map_computes_div_and_rsqrt_eps() {
        let mut steps = [MapStep::UNUSED; MAX_MAP_STEP_COUNT];
        steps[0] = MapStep {
            op: MapStepOp::Div,
            lhs: MapOperand::Input(0),
            rhs: MapOperand::Input(2),
        };
        steps[1] = MapStep {
            op: MapStepOp::RsqrtEps,
            lhs: MapOperand::Step(0),
            rhs: MapOperand::Input(1),
        };
        let program = MapProgram {
            input_count: 3,
            inputs: [MapInputView::UNUSED; MAX_MAP_INPUT_COUNT],
            step_count: 2,
            steps,
            output_step_index: 1,
            has_scalar_input: true,
        };
        let sum = 36.0f32;
        let eps = 1e-5f32;
        let dim = 4.0f32;
        let got = eval_scalar_harness::harness::<TestRuntime>(sum, eps, dim, program);
        let expected = 1.0f32 / (sum / dim + eps).sqrt();
        assert!(
            (got - expected).abs() <= 1e-6,
            "got {got}, expected {expected}"
        );
    }

    #[cube(harness)]
    fn eval_with_hold_mapped_harness<E: Float, N: Size>(
        in0: Vector<E, N>,
        in1: Vector<E, N>,
        #[comptime] program: MapProgram,
        #[comptime] held_step_index: Option<u8>,
    ) -> Vector<f32, N> {
        let mut loaded = Sequence::<Vector<f32, N>>::new();
        loaded.push(cast_to_f32::<E, N>(in0));
        loaded.push(cast_to_f32::<E, N>(in1));
        let (mapped, _) = eval_program_f32_with_hold::<E, N>(
            &loaded,
            in0,
            ComptimeOption::new_None(),
            program,
            held_step_index,
        );
        mapped
    }

    #[cube(harness)]
    fn eval_with_hold_held_harness<E: Float, N: Size>(
        in0: Vector<E, N>,
        in1: Vector<E, N>,
        #[comptime] program: MapProgram,
        #[comptime] held_step_index: Option<u8>,
    ) -> Vector<E, N> {
        let mut loaded = Sequence::<Vector<f32, N>>::new();
        loaded.push(cast_to_f32::<E, N>(in0));
        loaded.push(cast_to_f32::<E, N>(in1));
        let (_, held) = eval_program_f32_with_hold::<E, N>(
            &loaded,
            in0,
            ComptimeOption::new_None(),
            program,
            held_step_index,
        );
        held
    }

    fn add_then_square_program() -> MapProgram {
        let mut steps = [MapStep::UNUSED; MAX_MAP_STEP_COUNT];
        steps[0] = MapStep {
            op: MapStepOp::Add,
            lhs: MapOperand::Input(0),
            rhs: MapOperand::Input(1),
        };
        steps[1] = MapStep {
            op: MapStepOp::Mul,
            lhs: MapOperand::Step(0),
            rhs: MapOperand::Step(0),
        };
        MapProgram {
            input_count: 2,
            inputs: [MapInputView::UNUSED; MAX_MAP_INPUT_COUNT],
            step_count: 2,
            steps,
            output_step_index: 1,
            has_scalar_input: false,
        }
    }

    #[test]
    fn eval_program_f32_with_hold_rounds_held_step_for_downstream_steps() {
        let program = add_then_square_program();
        let a = [
            half::f16::from_f32(1.0),
            half::f16::from_f32(2.0),
            half::f16::from_f32(-3.0),
            half::f16::from_f32(0.5),
        ];
        let b = [
            half::f16::from_f32(0.0004),
            half::f16::from_f32(0.25),
            half::f16::from_f32(1.5),
            half::f16::from_f32(0.75),
        ];

        let held = eval_with_hold_held_harness::harness::<TestRuntime, half::f16, Const<4>>(
            &a,
            &b,
            program,
            Some(0),
        );
        let mapped = eval_with_hold_mapped_harness::harness::<TestRuntime, half::f16, Const<4>>(
            &a,
            &b,
            program,
            Some(0),
        );
        for i in 0..4 {
            let sum_f16 = half::f16::from_f32(a[i].to_f32() + b[i].to_f32());
            assert_eq!(held[i].to_bits(), sum_f16.to_bits());
            let expected_sq = sum_f16.to_f32() * sum_f16.to_f32();
            assert_eq!(mapped[i], expected_sq);
        }
    }

    #[test]
    fn eval_program_f32_with_hold_preserves_initial_held_when_none() {
        let program = add_then_square_program();
        let a = [
            half::f16::from_f32(1.0),
            half::f16::from_f32(2.0),
            half::f16::from_f32(-3.0),
            half::f16::from_f32(0.5),
        ];
        let b = [
            half::f16::from_f32(0.0004),
            half::f16::from_f32(0.25),
            half::f16::from_f32(1.5),
            half::f16::from_f32(0.75),
        ];
        let untouched = eval_with_hold_held_harness::harness::<TestRuntime, half::f16, Const<4>>(
            &a, &b, program, None,
        );
        for i in 0..4 {
            assert_eq!(untouched[i].to_bits(), a[i].to_bits());
        }
    }
}
