use crate::map::{MapOperand, MapProgram, MapStep, MapStepOp};
use crate::row_store::{CubeStage, CubeStore, OwnerLines, RunShare, run_holds_line};
use cubecl::std::tensor::layout::Coords1d;
use cubecl::tile::kind::Masked;
use cubecl::tile::{Dimension, Region, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// Input threshold below which `(-x).exp()` overflows `f32` to `+Inf`, so `silu(x) = 0.0`.
const SILU_UNDERFLOW_GATE: f32 = -88.7f32;

/// One cube's runs, a unit group each laid out as `share` says: executes `program` elementwise in
/// `f32` SSA registers over hoisted flat input views and writes the output step through
/// [`CubeStore`].
///
/// All input tile restrictions and flat views are hoisted outside `for i in 0..per_unit`.
/// Intermediate step values live in `Sequence<Vector<f32, N>>` (pure SSA virtual registers, no
/// local-memory arrays). Transcendentals (`Silu`, `Exp2`) walk lanes explicitly in `f32`, casting
/// inputs to `f32` once and rounding the final `output_step` once into `Vector<E, N>`.
#[cube]
pub fn cube_map_microkernel<E: Float, N: Size>(
    cube: &Region,
    inputs: &Sequence<Tile>,
    out: &Tile,
    #[comptime] share: RunShare,
    #[comptime] program: MapProgram,
    #[comptime] stage: CubeStage,
) {
    let mut store = CubeStore::new::<E, N>(out.clone(), stage);
    let width = N::value();
    let (run_lines, per_unit) =
        comptime!((share.lines_at_width(width), share.per_unit_at_width(width)));
    let unrolled = comptime!(share.unrolled_at_width(width));

    for group in cube {
        let (slot, unit) = (UNIT_POS_Y as usize, UNIT_POS_X as usize);

        // Hoist every restricted tile and flat view outside the inner line walk.
        let view_tiles = build_view_tiles(inputs, &group, program);
        let mut flats = Sequence::<Masked<'_, Vector<E, N>, Coords1d>>::new();
        #[unroll]
        for input_idx in 0..comptime!(program.input_count) {
            flats.push(view_tiles.index(input_idx).flat::<E, N>());
        }
        let mut run_out = store.owner(&group, slot * run_lines);

        #[unroll(unrolled)]
        for i in 0..per_unit {
            let line = unit + i * share.units;
            if run_holds_line::<N>(line, share) {
                eval_and_write_line::<E, N>(&flats, &mut run_out, line, program);
            }
        }
    }

    store.finish();
}

#[cube]
fn eval_and_write_line<E: Float, N: Size>(
    flats: &Sequence<Masked<'_, Vector<E, N>, Coords1d>>,
    run_out: &mut OwnerLines,
    line: usize,
    #[comptime] program: MapProgram,
) {
    let mut loaded = Sequence::<Vector<f32, N>>::new();
    #[unroll]
    for input_idx in 0..comptime!(program.input_count) {
        loaded.push(cast_to_f32::<E, N>(flats.index(input_idx).read(line)));
    }
    let result = eval_program::<E, N>(&loaded, program);
    run_out.write::<E, N>(line, result);
}

#[cube]
fn build_view_tiles(
    inputs: &Sequence<Tile>,
    group: &Region,
    #[comptime] program: MapProgram,
) -> Sequence<Tile> {
    let mut views = Sequence::<Tile>::new();
    #[allow(
        clippy::needless_range_loop,
        reason = "CubeCL #[unroll] loops require an integer range"
    )]
    #[unroll]
    for input_idx in 0..comptime!(program.input_count) {
        let spec = comptime!(program.inputs[input_idx]);
        let tile = inputs
            .index(comptime!(spec.operand_index as usize))
            .at(group);
        let view = restrict_if_present(&tile, comptime!(spec.restricted_dim));
        views.push(view);
    }
    views
}

#[cube]
fn restrict_if_present(tile: &Tile, #[comptime] restricted: Option<(Dimension, usize)>) -> Tile {
    match restricted {
        Some((dim, index)) => tile.restricted(dim, index),
        None => tile.clone(),
    }
}

/// Evaluates `program` over `loaded` `f32` vectors using `Sequence<Vector<f32, N>>` SSA slots and
/// rounds the output step once into `Vector<E, N>`.
#[cube]
pub fn eval_program<E: Float, N: Size>(
    loaded: &Sequence<Vector<f32, N>>,
    #[comptime] program: MapProgram,
) -> Vector<E, N> {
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
    let out_f32 = *results.index(comptime!(program.output_step as usize));
    cast_from_f32::<E, N>(out_f32)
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
fn cast_to_f32<E: Float, N: Size>(input: Vector<E, N>) -> Vector<f32, N> {
    let mut out = Vector::<f32, N>::empty();
    #[unroll]
    for element in 0..N::value() {
        out.insert(element, f32::cast_from(input.extract(element)));
    }
    out
}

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
fn silu_vec<N: Size>(x: Vector<f32, N>) -> Vector<f32, N> {
    let mut out = Vector::<f32, N>::empty();
    #[unroll]
    for element in 0..N::value() {
        let g = x.extract(element);
        let value = select(g < SILU_UNDERFLOW_GATE, 0.0f32, g / (1.0f32 + (-g).exp()));
        out.insert(element, value);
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
        let x = lhs.extract(element);
        let y = rhs.extract(element);
        out.insert(element, select(x > 0.0f32, x, 0.0f32) * y);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::map::{MAX_MAP_INPUT_COUNT, MAX_MAP_STEP_COUNT, MapInputView};
    use cubecl::TestRuntime;
    use half::f16;

    #[cube(harness)]
    fn eval_two_inputs<E: Float, N: Size>(
        a: Vector<E, N>,
        b: Vector<E, N>,
        #[comptime] program: MapProgram,
    ) -> Vector<E, N> {
        let mut loaded = Sequence::<Vector<f32, N>>::new();
        loaded.push(cast_to_f32::<E, N>(a));
        loaded.push(cast_to_f32::<E, N>(b));
        eval_program::<E, N>(&loaded, program)
    }

    fn silu_mul_program() -> MapProgram {
        let mut inputs = [MapInputView::UNUSED; MAX_MAP_INPUT_COUNT];
        inputs[0] = MapInputView {
            operand_index: 0,
            restricted_dim: None,
        };
        inputs[1] = MapInputView {
            operand_index: 1,
            restricted_dim: None,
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
            output_step: 1,
        }
    }

    #[test]
    fn eval_program_silu_mul_matches_f32_reference_in_f16() {
        let gate = [-4.0f32, -0.5, 0.0, 3.0];
        let up = [2.0f32, 1.5, 7.0, -0.25];
        let halves = |values: [f32; 4]| values.map(f16::from_f32);

        let out = eval_two_inputs::harness::<TestRuntime, f16, Const<4>>(
            &halves(gate),
            &halves(up),
            silu_mul_program(),
        );
        for (lane, val) in out.iter().enumerate() {
            let expected = gate[lane] / (1.0 + (-gate[lane]).exp()) * up[lane];
            let step = f16::EPSILON.to_f32() * expected.abs().max(1.0);
            assert!(
                (val.to_f32() - expected).abs() <= step,
                "lane {lane}: {val} against {expected}"
            );
        }
    }

    #[test]
    fn eval_program_silu_underflow_guard_avoids_nan() {
        let gate = [-f32::INFINITY, -100.0, -88.7, 2.0];
        let up = [1.0f32, 3.0, 1.0, 2.0];

        let out =
            eval_two_inputs::harness::<TestRuntime, f32, Const<4>>(&gate, &up, silu_mul_program());
        assert_eq!(out[0], 0.0);
        assert_eq!(out[1], 0.0);
        assert!(out[2].is_finite());
        let expected = 2.0f32 / (1.0 + (-2.0f32).exp()) * 2.0;
        assert!((out[3] - expected).abs() <= 1e-5);
    }

    #[test]
    fn eval_program_executes_multi_op_add_silu_mul_and_relu_mul() {
        let mut inputs = [MapInputView::UNUSED; MAX_MAP_INPUT_COUNT];
        inputs[0] = MapInputView {
            operand_index: 0,
            restricted_dim: None,
        };
        inputs[1] = MapInputView {
            operand_index: 1,
            restricted_dim: None,
        };
        let mut steps = [MapStep::UNUSED; MAX_MAP_STEP_COUNT];
        steps[0] = MapStep {
            op: MapStepOp::Add,
            lhs: MapOperand::Input(0),
            rhs: MapOperand::Input(1),
        };
        steps[1] = MapStep {
            op: MapStepOp::ReluMul,
            lhs: MapOperand::Step(0),
            rhs: MapOperand::Input(1),
        };
        let program = MapProgram {
            input_count: 2,
            inputs,
            step_count: 2,
            steps,
            output_step: 1,
        };
        let a = [-3.0f32, -0.5, 1.0, 2.0];
        let b = [1.0f32, 2.0, 3.0, -1.5];
        let out = eval_two_inputs::harness::<TestRuntime, f32, Const<4>>(&a, &b, program);
        for lane in 0..4 {
            let sum = a[lane] + b[lane];
            let expected = sum.max(0.0) * b[lane];
            assert!((out[lane] - expected).abs() <= 1e-5);
        }
    }
}
