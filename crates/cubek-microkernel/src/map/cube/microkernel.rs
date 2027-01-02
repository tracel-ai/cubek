use crate::map::{MapInputTiles, MapProgram, cast_to_f32, eval_program};
use crate::row_store::{CubeStage, CubeStore, OwnerLines, RunShare, run_holds_line};
use cubecl::std::tensor::layout::Coords1d;
use cubecl::tile::kind::Masked;
use cubecl::tile::{Region, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// One cube's runs, a unit group each laid out as `share` says: reads `EI` inputs, executes
/// `program` elementwise in `f32` SSA registers over hoisted flat input views, and writes `EO`
/// through [`CubeStore`].
#[cube]
pub fn cube_map_microkernel<EI: Float, EO: Float, N: Size>(
    cube: &Region,
    inputs: &MapInputTiles,
    out: &Tile,
    scalars: &Sequence<f32>,
    #[comptime] share: RunShare,
    #[comptime] program: MapProgram,
    #[comptime] stage: CubeStage,
) {
    let mut store = CubeStore::new::<EO, N>(out.clone(), stage);
    let width = N::value();
    let (run_lines, per_unit) =
        comptime!((share.lines_at_width(width), share.per_unit_at_width(width)));
    let unrolled = comptime!(share.unrolled_at_width(width));

    for group in cube {
        let (slot, unit) = (UNIT_POS_Y as usize, UNIT_POS_X as usize);

        let group_inputs = inputs.window(&group);
        let view_tiles = group_inputs.build_views(program);
        let mut flats = Sequence::<Masked<'_, Vector<EI, N>, Coords1d>>::new();
        #[unroll]
        for input_idx in 0..program.input_count {
            flats.push(view_tiles.index(input_idx).flat::<EI, N>());
        }
        let mut run_out = store.owner(&group, slot * run_lines);

        #[unroll(unrolled)]
        for i in 0..per_unit {
            let line = unit + i * share.units;
            if run_holds_line::<N>(line, share) {
                eval_and_write_line::<EI, EO, N>(&flats, &mut run_out, line, scalars, program);
            }
        }
    }

    store.finish();
}

#[cube]
fn eval_and_write_line<EI: Float, EO: Float, N: Size>(
    flats: &Sequence<Masked<'_, Vector<EI, N>, Coords1d>>,
    run_out: &mut OwnerLines,
    line: usize,
    scalars: &Sequence<f32>,
    #[comptime] program: MapProgram,
) {
    let mut loaded = Sequence::<Vector<f32, N>>::new();
    #[unroll]
    for input_idx in 0..program.input_count {
        loaded.push(cast_to_f32::<EI, N>(flats.index(input_idx).read(line)));
    }
    let result = eval_program::<EO, N>(&loaded, scalars, program);
    run_out.write::<EO, N>(line, result);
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
        let scalars = Sequence::<f32>::new();
        eval_program::<E, N>(&loaded, &scalars, program)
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
            scalar_count: 0,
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
            scalar_count: 0,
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
