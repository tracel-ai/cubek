use crate::map::{MapOperand, MapProgram, MapStep, MapStepOp};
use cubecl::{self as cubecl, cube, prelude::*};

/// Input threshold below which `(-x).exp()` overflows `f32` to `+Inf`, so `silu(x) = 0.0`.
const SILU_UNDERFLOW_GATE: f32 = -88.7f32;

/// Evaluates `program` over `loaded` `f32` vectors using `Sequence<Vector<f32, N>>` SSA slots and
/// returns the output step in `f32`.
///
/// # Assumptions
///
/// - `loaded` holds at least `program.input_count` vectors matching `program`'s input slots.
///
/// # Guarantees
///
/// - Evaluates every active step in order in `f32` with no intermediate rounding to narrower
///   storage types.
#[cube]
pub fn eval_program_f32<N: Size>(
    loaded: &Sequence<Vector<f32, N>>,
    #[comptime] program: MapProgram,
) -> Vector<f32, N> {
    let mut results = Sequence::<Vector<f32, N>>::new();
    #[allow(
        clippy::needless_range_loop,
        reason = "CubeCL #[unroll] loops require an integer range"
    )]
    #[unroll]
    for step_idx in 0..comptime!(program.step_count) {
        let step = comptime!(program.steps[step_idx]);
        results.push(eval_step::<N>(loaded, &results, step));
    }
    *results.index(comptime!(program.output_step as usize))
}

/// Evaluates `program` over `loaded` `f32` vectors using `Sequence<Vector<f32, N>>` SSA slots and
/// rounds the output step once into `Vector<E, N>`.
///
/// # Assumptions
///
/// - `loaded` holds at least `program.input_count` vectors matching `program`'s input slots.
///
/// # Guarantees
///
/// - Evaluates every active step in `f32` and rounds only the final output step into `Vector<E, N>`.
#[cube]
pub fn eval_program<E: Float, N: Size>(
    loaded: &Sequence<Vector<f32, N>>,
    #[comptime] program: MapProgram,
) -> Vector<E, N> {
    cast_from_f32::<E, N>(eval_program_f32::<N>(loaded, program))
}

/// Evaluates `program` over up to three scalar `f32` inputs using `Sequence<f32>` SSA slots
/// (unrolled at compile time, no local arrays).
///
/// # Assumptions
///
/// - Every `MapOperand::Input(i)` in `program` satisfies `i < 3`.
///
/// # Guarantees
///
/// - Evaluates every active step in order in `f32` and returns the scalar result of
///   `program.output_step`.
#[cube]
pub fn eval_scalar_map(in0: f32, in1: f32, in2: f32, #[comptime] program: MapProgram) -> f32 {
    let mut loaded = Sequence::<f32>::new();
    loaded.push(in0);
    loaded.push(in1);
    loaded.push(in2);

    let mut results = Sequence::<f32>::new();
    #[allow(
        clippy::needless_range_loop,
        reason = "CubeCL #[unroll] loops require an integer range"
    )]
    #[unroll]
    for step_idx in 0..comptime!(program.step_count) {
        let step = comptime!(program.steps[step_idx]);
        results.push(eval_scalar_step(&loaded, &results, step));
    }
    *results.index(comptime!(program.output_step as usize))
}

/// Casts every lane of `input` to `f32`.
///
/// # Guarantees
///
/// - Lane `i` of the returned vector equals `f32::cast_from(input[i])` for every lane `i < N`.
#[cube]
pub fn cast_to_f32<E: Float, N: Size>(input: Vector<E, N>) -> Vector<f32, N> {
    let mut out = Vector::<f32, N>::empty();
    #[unroll]
    for element in 0..N::value() {
        out.insert(element, f32::cast_from(input.extract(element)));
    }
    out
}

/// Rounds every lane of `input` once from `f32` to `E`.
#[cube]
fn cast_from_f32<E: Float, N: Size>(input: Vector<f32, N>) -> Vector<E, N> {
    let mut out = Vector::<E, N>::empty();
    #[unroll]
    for element in 0..N::value() {
        out.insert(element, E::cast_from(input.extract(element)));
    }
    out
}

#[cube]
fn eval_step<N: Size>(
    loaded: &Sequence<Vector<f32, N>>,
    results: &Sequence<Vector<f32, N>>,
    #[comptime] step: MapStep,
) -> Vector<f32, N> {
    match step.op {
        MapStepOp::Identity => read_operand::<N>(loaded, results, step.lhs),
        MapStepOp::Add => {
            read_operand::<N>(loaded, results, step.lhs)
                + read_operand::<N>(loaded, results, step.rhs)
        }
        MapStepOp::Sub => {
            read_operand::<N>(loaded, results, step.lhs)
                - read_operand::<N>(loaded, results, step.rhs)
        }
        MapStepOp::Mul => {
            read_operand::<N>(loaded, results, step.lhs)
                * read_operand::<N>(loaded, results, step.rhs)
        }
        MapStepOp::Div => {
            read_operand::<N>(loaded, results, step.lhs)
                / read_operand::<N>(loaded, results, step.rhs)
        }
        MapStepOp::RsqrtEps => rsqrt_eps_vec::<N>(
            read_operand::<N>(loaded, results, step.lhs),
            read_operand::<N>(loaded, results, step.rhs),
        ),
        MapStepOp::Silu => silu_vec::<N>(read_operand::<N>(loaded, results, step.lhs)),
        MapStepOp::Exp2 => exp2_vec::<N>(read_operand::<N>(loaded, results, step.lhs)),
        MapStepOp::ReluMul => relu_mul_vec::<N>(
            read_operand::<N>(loaded, results, step.lhs),
            read_operand::<N>(loaded, results, step.rhs),
        ),
        MapStepOp::Zero => Vector::<f32, N>::new(0.0f32),
    }
}

#[cube]
fn read_operand<N: Size>(
    loaded: &Sequence<Vector<f32, N>>,
    results: &Sequence<Vector<f32, N>>,
    #[comptime] operand: MapOperand,
) -> Vector<f32, N> {
    match operand {
        MapOperand::Input(idx) => *loaded.index(comptime!(idx as usize)),
        MapOperand::Step(idx) => *results.index(comptime!(idx as usize)),
        MapOperand::Unused => Vector::<f32, N>::new(0.0f32),
    }
}

#[cube]
fn eval_scalar_step(
    loaded: &Sequence<f32>,
    results: &Sequence<f32>,
    #[comptime] step: MapStep,
) -> f32 {
    match step.op {
        MapStepOp::Identity => read_scalar_operand(loaded, results, step.lhs),
        MapStepOp::Add => {
            read_scalar_operand(loaded, results, step.lhs)
                + read_scalar_operand(loaded, results, step.rhs)
        }
        MapStepOp::Sub => {
            read_scalar_operand(loaded, results, step.lhs)
                - read_scalar_operand(loaded, results, step.rhs)
        }
        MapStepOp::Mul => {
            read_scalar_operand(loaded, results, step.lhs)
                * read_scalar_operand(loaded, results, step.rhs)
        }
        MapStepOp::Div => {
            read_scalar_operand(loaded, results, step.lhs)
                / read_scalar_operand(loaded, results, step.rhs)
        }
        MapStepOp::RsqrtEps => rsqrt_eps_scalar(
            read_scalar_operand(loaded, results, step.lhs),
            read_scalar_operand(loaded, results, step.rhs),
        ),
        MapStepOp::Silu => silu_scalar(read_scalar_operand(loaded, results, step.lhs)),
        MapStepOp::Exp2 => read_scalar_operand(loaded, results, step.lhs).exp2(),
        MapStepOp::ReluMul => relu_mul_scalar(
            read_scalar_operand(loaded, results, step.lhs),
            read_scalar_operand(loaded, results, step.rhs),
        ),
        MapStepOp::Zero => 0.0f32,
    }
}

#[cube]
fn read_scalar_operand(
    loaded: &Sequence<f32>,
    results: &Sequence<f32>,
    #[comptime] operand: MapOperand,
) -> f32 {
    match operand {
        MapOperand::Input(idx) => *loaded.index(comptime!(idx as usize)),
        MapOperand::Step(idx) => *results.index(comptime!(idx as usize)),
        MapOperand::Unused => 0.0f32,
    }
}

#[cube]
fn rsqrt_eps_scalar(value: f32, eps: f32) -> f32 {
    1.0f32 / (value + eps).sqrt()
}

#[cube]
fn silu_scalar(value: f32) -> f32 {
    select(
        value < SILU_UNDERFLOW_GATE,
        0.0f32,
        value / (1.0f32 + (-value).exp()),
    )
}

#[cube]
fn relu_mul_scalar(lhs: f32, rhs: f32) -> f32 {
    select(lhs > 0.0f32, lhs, 0.0f32) * rhs
}

#[cube]
fn rsqrt_eps_vec<N: Size>(lhs: Vector<f32, N>, rhs: Vector<f32, N>) -> Vector<f32, N> {
    let mut out = Vector::<f32, N>::empty();
    #[unroll]
    for element in 0..N::value() {
        out.insert(
            element,
            rsqrt_eps_scalar(lhs.extract(element), rhs.extract(element)),
        );
    }
    out
}

#[cube]
fn silu_vec<N: Size>(x: Vector<f32, N>) -> Vector<f32, N> {
    let mut out = Vector::<f32, N>::empty();
    #[unroll]
    for element in 0..N::value() {
        out.insert(element, silu_scalar(x.extract(element)));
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
        out.insert(
            element,
            relu_mul_scalar(lhs.extract(element), rhs.extract(element)),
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
        eval_scalar_map(in0, in1, in2, program)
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
            output_step: 1,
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
}
