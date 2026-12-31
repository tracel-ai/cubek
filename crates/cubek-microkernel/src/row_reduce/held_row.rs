use crate::map::{MapProgram, eval_program, eval_program_f32};
use crate::row_reduce::{RowAmax, RowReduceProgram};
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

    /// Reads unit `unit`'s lines of `input` into registers, combined with `addend`'s under
    /// `program.load` and written to `sum` when given, evaluates `program.prologue` in `f32`, masks
    /// out-of-run lines to `program.monoid`'s identity, and returns the combined partial.
    pub fn load(
        &mut self,
        input: &Tile,
        addend: &ComptimeOption<Tile>,
        sum: &ComptimeOption<Tile>,
        unit: usize,
        #[comptime] program: RowReduceProgram,
    ) -> f32 {
        load_lines::<E, N>(
            &mut self.lines,
            input,
            addend,
            sum,
            unit,
            self.shape,
            program,
        )
    }

    /// Evaluates `program.epilogue` in `f32` over each held line, `post_scalar`, and optional
    /// `aux` tile, rounds once to `Vector<E, N>`, writes in-run lines to `out`, and records
    /// what lands into `amax`.
    pub fn write(
        &self,
        aux: &ComptimeOption<Tile>,
        out: &mut OwnerLines,
        amax: &mut RowAmax,
        unit: usize,
        post_scalar: f32,
        #[comptime] program: RowReduceProgram,
    ) {
        write_lines::<E, N>(
            &self.lines,
            aux,
            out,
            amax,
            unit,
            post_scalar,
            self.shape,
            program,
        );
    }
}

/// Windows an optional auxiliary tile onto `region` at compile time when present.
#[cube]
pub fn window_optional(tile: &ComptimeOption<Tile>, region: &Region) -> ComptimeOption<Tile> {
    tile.as_ref().map(|aux| aux.at(region))
}

#[cube]
fn write_lines<E: Float, N: Size>(
    lines: &Array<Vector<E, N>>,
    aux: &ComptimeOption<Tile>,
    out: &mut OwnerLines,
    amax: &mut RowAmax,
    unit: usize,
    post_scalar: f32,
    #[comptime] shape: RunShare,
    #[comptime] program: RowReduceProgram,
) {
    let width = N::value();
    let per_unit = comptime!(shape.per_unit_at_width(width));
    let unrolled = comptime!(shape.unrolled_at_width(width));
    let aux_flat = aux.as_ref().map(|tile| tile.flat::<E, N>());
    let post_vec = Vector::<f32, N>::new(post_scalar);

    #[unroll(unrolled)]
    for i in 0..per_unit {
        let line = unit + i * shape.units;
        if run_holds_line::<N>(line, shape) {
            eval_and_write_line::<E, N>(
                lines[i],
                &aux_flat,
                out,
                amax,
                line,
                post_vec,
                program.epilogue,
            );
        }
    }
}

#[cube]
fn eval_and_write_line<E: Float, N: Size>(
    held: Vector<E, N>,
    aux_flat: &ComptimeOption<Masked<'_, Vector<E, N>, Coords1d>>,
    out: &mut OwnerLines,
    amax: &mut RowAmax,
    line: usize,
    post_vec: Vector<f32, N>,
    #[comptime] epilogue: crate::map::MapProgram,
) {
    let mut loaded = Sequence::<Vector<f32, N>>::new();
    loaded.push(Vector::<f32, N>::cast_from(held));
    loaded.push(post_vec);
    #[comptime]
    match aux_flat {
        ComptimeOption::Some(flat) => {
            loaded.push(Vector::<f32, N>::cast_from(flat.read(line)));
        }
        ComptimeOption::None => {}
    }
    let out_f32 = eval_program_f32::<N>(&loaded, ComptimeOption::new_None(), epilogue);
    let value = Vector::<E, N>::cast_from(out_f32);
    out.write::<E, N>(line, value);
    amax.record::<E, N>(&*out, line, value);
}

#[cube]
fn load_lines<E: Float, N: Size>(
    lines: &mut Array<Vector<E, N>>,
    input: &Tile,
    addend: &ComptimeOption<Tile>,
    sum: &ComptimeOption<Tile>,
    unit: usize,
    #[comptime] shape: RunShare,
    #[comptime] program: RowReduceProgram,
) -> f32 {
    let width = N::value();
    let (run_lines, per_unit) =
        comptime!((shape.lines_at_width(width), shape.per_unit_at_width(width)));
    let unrolled = comptime!(shape.unrolled_at_width(width));
    let monoid = program.monoid;
    let read = input.flat::<E, N>();
    let addend_flat = addend.as_ref().map(|tile| tile.flat::<E, N>());
    let identity = Vector::<f32, N>::new(Monoid::identity::<f32>(monoid));

    let mut partial = Monoid::identity::<f32>(monoid);
    #[unroll(unrolled)]
    for i in 0..per_unit {
        let line = unit + i * shape.units;
        let at = min(line, run_lines - 1);
        let held = form_line::<E, N>(read.read(at), &addend_flat, at, program.load);
        lines[i] = held;
        #[comptime]
        match sum {
            ComptimeOption::Some(window) => {
                write_run_line::<E, N>(window, held, line, run_holds_line::<N>(line, shape))
            }
            ComptimeOption::None => {}
        }
        let mut loaded = Sequence::<Vector<f32, N>>::new();
        loaded.push(Vector::<f32, N>::cast_from(held));
        let mapped = eval_program_f32::<N>(&loaded, ComptimeOption::new_None(), program.prologue);
        let masked = select(run_holds_line::<N>(line, shape), mapped, identity);
        partial = monoid.combine::<f32>(partial, Monoid::reduce::<f32, N>(masked, width, monoid));
    }

    partial
}

#[cube]
fn form_line<E: Float, N: Size>(
    read: Vector<E, N>,
    addend_flat: &ComptimeOption<Masked<'_, Vector<E, N>, Coords1d>>,
    at: usize,
    #[comptime] load: Option<MapProgram>,
) -> Vector<E, N> {
    #[comptime]
    match addend_flat {
        ComptimeOption::Some(flat) => add_line::<E, N>(
            read,
            flat.read(at),
            comptime!(load.expect("an addend comes with a load program")),
        ),
        ComptimeOption::None => held_alone::<E, N>(read, load),
    }
}

#[cube]
fn held_alone<E: Float, N: Size>(
    read: Vector<E, N>,
    #[comptime] load: Option<MapProgram>,
) -> Vector<E, N> {
    comptime!(assert!(load.is_none(), "a load program takes an addend"));
    read
}

#[cube]
fn add_line<E: Float, N: Size>(
    read: Vector<E, N>,
    addend: Vector<E, N>,
    #[comptime] load: MapProgram,
) -> Vector<E, N> {
    let mut loaded = Sequence::<Vector<f32, N>>::new();
    loaded.push(Vector::<f32, N>::cast_from(read));
    loaded.push(Vector::<f32, N>::cast_from(addend));
    eval_program::<E, N>(&loaded, ComptimeOption::new_None(), load)
}

/// Skips the lines past the run's end, whose clamped read would rewrite the last one.
#[cube]
fn write_run_line<E: Float, N: Size>(window: &Tile, held: Vector<E, N>, line: usize, in_run: bool) {
    if in_run {
        write_window_line::<E, N>(window, held, line)
    }
}

#[cube]
fn write_window_line<E: Float, N: Size>(window: &Tile, held: Vector<E, N>, line: usize) {
    let mut out = OwnerLines::from_window(window.clone());
    out.write::<E, N>(line, held);
}
