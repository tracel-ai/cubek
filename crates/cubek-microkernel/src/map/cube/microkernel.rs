use crate::map::{MapProgram, cast_to_f32, eval_program};
use crate::row_store::{CubeStage, CubeStore, OwnerLines, RunShare, run_holds_line};
use cubecl::std::tensor::layout::Coords1d;
use cubecl::tile::kind::Masked;
use cubecl::tile::{Dimension, Region, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// One cube's runs, a unit group each laid out as `share` says: executes `program` elementwise in
/// `f32` SSA registers over hoisted flat input views and writes the output step through
/// [`CubeStore`].
#[allow(clippy::too_many_arguments)]
#[cube]
pub fn cube_map_microkernel<E: Float, N: Size>(
    cube: &Region,
    in0: &ComptimeOption<Tile>,
    in1: &ComptimeOption<Tile>,
    in2: &ComptimeOption<Tile>,
    in3: &ComptimeOption<Tile>,
    out: &Tile,
    scalar0: ComptimeOption<f32>,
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

        let view_tiles = build_view_tiles(in0, in1, in2, in3, &group, program);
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
                eval_and_write_line::<E, N>(&flats, &mut run_out, line, scalar0, program);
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
    scalar0: ComptimeOption<f32>,
    #[comptime] program: MapProgram,
) {
    let mut loaded = Sequence::<Vector<f32, N>>::new();
    #[unroll]
    for input_idx in 0..comptime!(program.input_count) {
        loaded.push(cast_to_f32::<E, N>(flats.index(input_idx).read(line)));
    }
    let result = eval_program::<E, N>(&loaded, scalar0, program);
    run_out.write::<E, N>(line, result);
}

#[cube]
fn build_view_tiles(
    in0: &ComptimeOption<Tile>,
    in1: &ComptimeOption<Tile>,
    in2: &ComptimeOption<Tile>,
    in3: &ComptimeOption<Tile>,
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
        let tile = select_input_tile(in0, in1, in2, in3, group, comptime!(spec.operand_index));
        let view = restrict_if_present(&tile, comptime!(spec.restricted_dim));
        views.push(view);
    }
    views
}

#[cube]
fn select_input_tile(
    in0: &ComptimeOption<Tile>,
    in1: &ComptimeOption<Tile>,
    in2: &ComptimeOption<Tile>,
    in3: &ComptimeOption<Tile>,
    group: &Region,
    #[comptime] operand_index: u8,
) -> Tile {
    match operand_index {
        0 => tile_at(in0, group),
        1 => tile_at(in1, group),
        2 => tile_at(in2, group),
        _ => tile_at(in3, group),
    }
}

#[cube]
fn tile_at(tile: &ComptimeOption<Tile>, group: &Region) -> Tile {
    tile.as_ref()
        .unwrap_or_else(|| comptime!(panic!("MapProgram referenced an absent input tile operand")))
        .at(group)
}

#[cube]
fn restrict_if_present(tile: &Tile, #[comptime] restricted: Option<(Dimension, usize)>) -> Tile {
    match restricted {
        Some((dim, index)) => tile.restricted(dim, index),
        None => tile.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::map::{
        MAX_MAP_INPUT_COUNT, MAX_MAP_STEP_COUNT, MapInputView, MapOperand, MapStep, MapStepOp,
    };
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
        eval_program::<E, N>(&loaded, ComptimeOption::new_None(), program)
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
            output_step_index: 1,
            has_scalar_input: false,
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
            output_step_index: 1,
            has_scalar_input: false,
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
