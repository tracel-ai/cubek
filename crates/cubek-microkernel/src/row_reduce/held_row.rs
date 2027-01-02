use crate::map::{eval_program_f32, eval_program_f32_with_hold, finite_max_abs};
use crate::row_reduce::{RowReduceAuxTiles, RowReduceProgram, RowReduceSecondPass};
use crate::row_store::{OwnerLines, RunShare, run_holds_line};
use cubecl::std::tensor::layout::Coords1d;
use cubecl::tile::kind::{Masked, MaskedMut};
use cubecl::tile::{Monoid, Region, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// One unit's share of an owner's row held in registers between the load/prologue pass, optional
/// second pass, and the epilogue/write pass.
///
/// Unit `unit` holds lines `unit + i * units` of its owner's run ([`RunShare`]) at held element
/// `EH` and vector width `N`; shares past [`RunShare::MAX_UNROLLED_LINES`] walk in a loop.
#[derive(CubeType)]
pub struct HeldRow<EH: Float, N: Size> {
    lines: Array<Vector<EH, N>>,
    #[cube(comptime)]
    shape: RunShare,
}

#[cube]
impl<EH: Float, N: Size> HeldRow<EH, N> {
    /// Allocates registers for one unit's share of a row laid out as `shape` says.
    pub fn new(#[comptime] shape: RunShare) -> Self {
        let width = N::value();
        HeldRow::<EH, N> {
            lines: Array::new(comptime!(shape.per_unit_at_width(width))),
            shape,
        }
    }

    /// Reads unit `unit`'s lines of `input` (and optional `input1`) in `EI`, evaluates
    /// `program.prologue` in `f32`, writes in-run held `EI` lines to optional `side_out`, stores
    /// the held line cast to `EH` in registers, masks out-of-run lines to `program.monoid`'s
    /// identity, and returns the combined partial.
    pub fn load<EI: Float>(
        &mut self,
        input: &Tile,
        input1: &ComptimeOption<Tile>,
        side_out: &ComptimeOption<Tile>,
        unit: usize,
        scalars: &Sequence<f32>,
        #[comptime] program: RowReduceProgram,
    ) -> f32 {
        load_lines::<EI, EH, N>(
            &mut self.lines,
            input,
            input1,
            side_out,
            unit,
            scalars,
            self.shape,
            program,
        )
    }

    /// Evaluates `second.mid_map` in `f32` over `(held_f32, first_post_scalar)` and runtime
    /// `scalars`, overwrites `self.lines[i]` in-place at `second.held_step_index` when `Some`,
    /// masks out-of-run lines to `second.monoid`'s identity, and returns the combined partial.
    pub fn transform(
        &mut self,
        unit: usize,
        first_post_scalar: f32,
        scalars: &Sequence<f32>,
        #[comptime] second: RowReduceSecondPass,
    ) -> f32 {
        transform_lines::<EH, N>(
            &mut self.lines,
            unit,
            first_post_scalar,
            scalars,
            self.shape,
            second,
        )
    }

    /// Evaluates `program.epilogue` in `f32` over each held line, `post_scalar`, hoisted `EI`
    /// auxiliary tiles `aux`, and runtime `scalars`, rounds once to `Vector<EO, N>`, writes
    /// in-run lines to `out`, and returns this unit's largest finite output magnitude (`0.0` when
    /// `!program.has_amax_output`).
    pub fn write<EI: Float, EO: Float>(
        &self,
        aux: &RowReduceAuxTiles,
        out: &mut OwnerLines,
        unit: usize,
        post_scalar: f32,
        scalars: &Sequence<f32>,
        #[comptime] program: RowReduceProgram,
    ) -> f32 {
        write_lines::<EI, EH, EO, N>(
            &self.lines,
            aux,
            out,
            unit,
            post_scalar,
            scalars,
            self.shape,
            program,
        )
    }
}

/// Windows an optional tile onto `region` at compile time when present.
///
/// # Assumptions
///
/// - When `tile` is `ComptimeOption::Some(t)`, `region` is a valid window within `t`'s space.
///
/// # Guarantees
///
/// - Returns `ComptimeOption::Some(t.at(region))` when `tile` is `ComptimeOption::Some(t)`, and
///   `ComptimeOption::None` when `tile` is `ComptimeOption::None`.
#[cube]
pub fn window_optional(tile: &ComptimeOption<Tile>, region: &Region) -> ComptimeOption<Tile> {
    tile.as_ref().map(|aux| aux.at(region))
}

#[cube]
fn transform_lines<EH: Float, N: Size>(
    lines: &mut Array<Vector<EH, N>>,
    unit: usize,
    first_post_scalar: f32,
    scalars: &Sequence<f32>,
    #[comptime] shape: RunShare,
    #[comptime] second: RowReduceSecondPass,
) -> f32 {
    let width = N::value();
    let per_unit = comptime!(shape.per_unit_at_width(width));
    let unrolled = comptime!(shape.unrolled_at_width(width));
    let monoid = second.monoid;
    let post_vec = Vector::<f32, N>::new(first_post_scalar);
    let identity = Vector::<f32, N>::new(Monoid::identity::<f32>(monoid));
    let mut partial = Monoid::identity::<f32>(monoid);

    #[unroll(unrolled)]
    for i in 0..per_unit {
        let line = unit + i * shape.units;
        let current = lines[i];
        let mut loaded = Sequence::<Vector<f32, N>>::new();
        loaded.push(Vector::<f32, N>::cast_from(current));
        loaded.push(post_vec);
        let (mapped, next_held) = eval_program_f32_with_hold::<EH, N>(
            &loaded,
            current,
            scalars,
            second.mid_map,
            second.held_step_index,
        );
        lines[i] = next_held;
        let in_run = run_holds_line::<N>(line, shape);
        let masked = select(in_run, mapped, identity);
        partial = monoid.combine::<f32>(partial, Monoid::reduce::<f32, N>(masked, width, monoid));
    }

    partial
}

#[cube]
fn write_lines<EI: Float, EH: Float, EO: Float, N: Size>(
    lines: &Array<Vector<EH, N>>,
    aux: &RowReduceAuxTiles,
    out: &mut OwnerLines,
    unit: usize,
    post_scalar: f32,
    scalars: &Sequence<f32>,
    #[comptime] shape: RunShare,
    #[comptime] program: RowReduceProgram,
) -> f32 {
    let width = N::value();
    let per_unit = comptime!(shape.per_unit_at_width(width));
    let unrolled = comptime!(shape.unrolled_at_width(width));
    let aux_flats = aux.flat_sequence::<EI, N>(program.aux_input_count);
    let post_vec = Vector::<f32, N>::new(post_scalar);
    let mut local_amax = 0.0f32;

    #[unroll(unrolled)]
    for i in 0..per_unit {
        let line = unit + i * shape.units;
        if run_holds_line::<N>(line, shape) {
            local_amax = eval_and_write_line::<EI, EH, EO, N>(
                lines[i], &aux_flats, out, line, post_vec, scalars, local_amax, program,
            );
        }
    }

    local_amax
}

#[cube]
fn eval_and_write_line<EI: Float, EH: Float, EO: Float, N: Size>(
    held: Vector<EH, N>,
    aux_flats: &Sequence<Masked<'_, Vector<EI, N>, Coords1d>>,
    out: &mut OwnerLines,
    line: usize,
    post_vec: Vector<f32, N>,
    scalars: &Sequence<f32>,
    local_amax: f32,
    #[comptime] program: RowReduceProgram,
) -> f32 {
    let mut loaded = Sequence::<Vector<f32, N>>::new();
    loaded.push(Vector::<f32, N>::cast_from(held));
    loaded.push(post_vec);
    #[unroll]
    for aux_idx in 0..program.aux_input_count {
        loaded.push(Vector::<f32, N>::cast_from(
            aux_flats.index(aux_idx).read(line),
        ));
    }
    let out_f32 = eval_program_f32::<N>(&loaded, scalars, program.epilogue);
    let out_vec = Vector::<EO, N>::cast_from(out_f32);
    out.write::<EO, N>(line, out_vec);
    maybe_update_local_amax::<EO, N>(local_amax, out_vec, program.has_amax_output)
}

#[cube]
fn maybe_update_local_amax<EO: Float, N: Size>(
    local_amax: f32,
    out_vec: Vector<EO, N>,
    #[comptime] has_amax_output: bool,
) -> f32 {
    if has_amax_output {
        Monoid::Max.combine::<f32>(local_amax, finite_max_abs::<EO, N>(out_vec))
    } else {
        local_amax
    }
}

#[cube]
fn push_optional_line<E: Float, N: Size>(
    loaded: &mut Sequence<Vector<f32, N>>,
    flat: &ComptimeOption<Masked<'_, Vector<E, N>, Coords1d>>,
    line: usize,
) {
    #[comptime]
    match flat {
        ComptimeOption::Some(read) => loaded.push(Vector::<f32, N>::cast_from(read.read(line))),
        ComptimeOption::None => {}
    }
}

#[cube]
fn maybe_write_side_line<E: Float, N: Size>(
    side_flat: &mut ComptimeOption<MaskedMut<'_, Vector<E, N>, Coords1d>>,
    line: usize,
    held: Vector<E, N>,
    in_run: bool,
) {
    #[comptime]
    match side_flat {
        ComptimeOption::Some(flat) => write_side_line_if::<E, N>(flat, line, held, in_run),
        ComptimeOption::None => {}
    }
}

#[cube]
fn write_side_line_if<E: Float, N: Size>(
    flat: &mut MaskedMut<'_, Vector<E, N>, Coords1d>,
    line: usize,
    held: Vector<E, N>,
    in_run: bool,
) {
    if in_run {
        flat.write(line, held);
    }
}

#[cube]
fn load_lines<EI: Float, EH: Float, N: Size>(
    lines: &mut Array<Vector<EH, N>>,
    input: &Tile,
    input1: &ComptimeOption<Tile>,
    side_out: &ComptimeOption<Tile>,
    unit: usize,
    scalars: &Sequence<f32>,
    #[comptime] shape: RunShare,
    #[comptime] program: RowReduceProgram,
) -> f32 {
    let width = N::value();
    let (run_lines, per_unit) =
        comptime!((shape.lines_at_width(width), shape.per_unit_at_width(width)));
    let unrolled = comptime!(shape.unrolled_at_width(width));
    let monoid = program.monoid;
    let read = input.flat::<EI, N>();
    let read1 = input1.as_ref().map(|tile| tile.flat::<EI, N>());
    let mut side_window = side_out.clone();
    let mut side_flat = side_window.as_mut().map(|tile| tile.flat_mut::<EI, N>());
    let identity = Vector::<f32, N>::new(Monoid::identity::<f32>(monoid));

    let mut partial = Monoid::identity::<f32>(monoid);
    #[unroll(unrolled)]
    for i in 0..per_unit {
        let line = unit + i * shape.units;
        let clamped = min(line, run_lines - 1);
        let raw_in0 = read.read(clamped);
        let mut loaded = Sequence::<Vector<f32, N>>::new();
        loaded.push(Vector::<f32, N>::cast_from(raw_in0));
        push_optional_line::<EI, N>(&mut loaded, &read1, clamped);
        let (mapped, held_ei) = eval_program_f32_with_hold::<EI, N>(
            &loaded,
            raw_in0,
            scalars,
            program.prologue,
            program.held_step_index,
        );
        lines[i] = Vector::<EH, N>::cast_from(held_ei);
        let in_run = run_holds_line::<N>(line, shape);
        maybe_write_side_line::<EI, N>(&mut side_flat, line, held_ei, in_run);
        let masked = select(in_run, mapped, identity);
        partial = monoid.combine::<f32>(partial, Monoid::reduce::<f32, N>(masked, width, monoid));
    }

    partial
}
