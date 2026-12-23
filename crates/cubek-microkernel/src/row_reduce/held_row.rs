use crate::map::eval_program_f32;
use crate::row_reduce::RowReduceProgram;
use crate::row_store::{OwnerLines, RunShare, run_holds_line};
use cubecl::std::tensor::layout::Coords1d;
use cubecl::tile::kind::Masked;
use cubecl::tile::{Monoid, Region, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// One unit's share of an owner's row held in registers between the load/prologue pass and the
/// epilogue/write pass.
///
/// Unit `unit` holds lines `unit + i * units` of its owner's run ([`RunShare`]) at the vector
/// width `N` the tile binds at; shares past [`RunShare::MAX_UNROLLED_LINES`] walk in a loop.
#[derive(CubeType)]
pub struct HeldRow<E: Float, N: Size> {
    lines: Array<Vector<E, N>>,
    #[cube(comptime)]
    shape: RunShare,
}

#[cube]
impl<E: Float, N: Size> HeldRow<E, N> {
    /// Allocates registers for one unit's share of a row laid out as `shape` says.
    pub fn new(#[comptime] shape: RunShare) -> Self {
        let width = N::value();
        HeldRow::<E, N> {
            lines: Array::new(comptime!(shape.per_unit_at_width(width))),
            shape,
        }
    }

    /// Reads unit `unit`'s lines of `input` into registers, evaluates `program.prologue` in `f32`,
    /// masks out-of-run lines to `program.monoid`'s identity, and returns the combined partial.
    pub fn load(
        &mut self,
        input: &Tile,
        unit: usize,
        #[comptime] program: RowReduceProgram,
    ) -> f32 {
        load_lines::<E, N>(&mut self.lines, input, unit, self.shape, program)
    }

    /// Evaluates `program.epilogue` in `f32` over each held line, `post_scalar`, and optional
    /// `aux` tile, rounds once to `Vector<E, N>`, and writes in-run lines to `out`.
    pub fn write(
        &self,
        aux: &ComptimeOption<Tile>,
        out: &mut OwnerLines,
        unit: usize,
        post_scalar: f32,
        #[comptime] program: RowReduceProgram,
    ) {
        #[comptime]
        match aux {
            ComptimeOption::Some(aux_tile) => write_lines_with_aux::<E, N>(
                &self.lines,
                aux_tile,
                out,
                unit,
                post_scalar,
                self.shape,
                program,
            ),
            ComptimeOption::None => write_lines_without_aux::<E, N>(
                &self.lines,
                out,
                unit,
                post_scalar,
                self.shape,
                program,
            ),
        }
    }
}

/// Windows an optional auxiliary tile onto `region` at compile time when present.
#[cube]
pub fn window_optional(tile: &ComptimeOption<Tile>, region: &Region) -> ComptimeOption<Tile> {
    #[comptime]
    match tile {
        ComptimeOption::Some(aux) => ComptimeOption::new_Some(aux.at(region)),
        ComptimeOption::None => ComptimeOption::new_None(),
    }
}

#[cube]
fn load_lines<E: Float, N: Size>(
    lines: &mut Array<Vector<E, N>>,
    input: &Tile,
    unit: usize,
    #[comptime] shape: RunShare,
    #[comptime] program: RowReduceProgram,
) -> f32 {
    let width = N::value();
    let (run_lines, per_unit) =
        comptime!((shape.lines_at_width(width), shape.per_unit_at_width(width)));
    let unrolled = comptime!(shape.unrolled_at_width(width));
    let monoid = comptime!(program.monoid);
    let read = input.flat::<E, N>();
    let identity = Vector::<f32, N>::new(Monoid::identity::<f32>(monoid));

    let mut partial = Monoid::identity::<f32>(monoid);
    #[unroll(unrolled)]
    for i in 0..per_unit {
        let line = unit + i * shape.units;
        let held = read.read(min(line, run_lines - 1));
        lines[i] = held;
        let mut loaded = Sequence::<Vector<f32, N>>::new();
        loaded.push(Vector::<f32, N>::cast_from(held));
        let mapped = eval_program_f32::<N>(&loaded, program.prologue);
        let masked = select(run_holds_line::<N>(line, shape), mapped, identity);
        partial = monoid.combine::<f32>(partial, Monoid::reduce::<f32, N>(masked, width, monoid));
    }

    partial
}

#[cube]
fn write_lines_with_aux<E: Float, N: Size>(
    lines: &Array<Vector<E, N>>,
    aux: &Tile,
    out: &mut OwnerLines,
    unit: usize,
    post_scalar: f32,
    #[comptime] shape: RunShare,
    #[comptime] program: RowReduceProgram,
) {
    let width = N::value();
    let per_unit = comptime!(shape.per_unit_at_width(width));
    let unrolled = comptime!(shape.unrolled_at_width(width));
    let aux_flat = aux.flat::<E, N>();
    let post_vec = Vector::<f32, N>::new(post_scalar);

    #[unroll(unrolled)]
    for i in 0..per_unit {
        let line = unit + i * shape.units;
        if run_holds_line::<N>(line, shape) {
            eval_and_write_with_aux::<E, N>(
                lines[i],
                &aux_flat,
                out,
                line,
                post_vec,
                program.epilogue,
            );
        }
    }
}

#[cube]
fn eval_and_write_with_aux<E: Float, N: Size>(
    held: Vector<E, N>,
    aux_flat: &Masked<'_, Vector<E, N>, Coords1d>,
    out: &mut OwnerLines,
    line: usize,
    post_vec: Vector<f32, N>,
    #[comptime] epilogue: crate::map::MapProgram,
) {
    let mut loaded = Sequence::<Vector<f32, N>>::new();
    loaded.push(Vector::<f32, N>::cast_from(held));
    loaded.push(post_vec);
    loaded.push(Vector::<f32, N>::cast_from(aux_flat.read(line)));
    let out_f32 = eval_program_f32::<N>(&loaded, epilogue);
    out.write::<E, N>(line, Vector::<E, N>::cast_from(out_f32));
}

#[cube]
fn write_lines_without_aux<E: Float, N: Size>(
    lines: &Array<Vector<E, N>>,
    out: &mut OwnerLines,
    unit: usize,
    post_scalar: f32,
    #[comptime] shape: RunShare,
    #[comptime] program: RowReduceProgram,
) {
    let width = N::value();
    let per_unit = comptime!(shape.per_unit_at_width(width));
    let unrolled = comptime!(shape.unrolled_at_width(width));
    let post_vec = Vector::<f32, N>::new(post_scalar);

    #[unroll(unrolled)]
    for i in 0..per_unit {
        let line = unit + i * shape.units;
        if run_holds_line::<N>(line, shape) {
            eval_and_write_without_aux::<E, N>(lines[i], out, line, post_vec, program.epilogue);
        }
    }
}

#[cube]
fn eval_and_write_without_aux<E: Float, N: Size>(
    held: Vector<E, N>,
    out: &mut OwnerLines,
    line: usize,
    post_vec: Vector<f32, N>,
    #[comptime] epilogue: crate::map::MapProgram,
) {
    let mut loaded = Sequence::<Vector<f32, N>>::new();
    loaded.push(Vector::<f32, N>::cast_from(held));
    loaded.push(post_vec);
    let out_f32 = eval_program_f32::<N>(&loaded, epilogue);
    out.write::<E, N>(line, Vector::<E, N>::cast_from(out_f32));
}
