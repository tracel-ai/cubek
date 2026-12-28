use crate::codebook::{CodebookStepReader, CodebookStepReaderExpand, HeldRows, LineDeal, StepWalk};
use cubecl::tile::kind::{Decoded, HeldLines};
use cubecl::tile::layout::PageEntry;
use cubecl::tile::{Monoid, Region, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// Step reader over packed codebook words under each row's norm, with an optional QJL
/// sign-codebook residual tile appended as the second half of each row. A unit holds its lines as
/// the words that store them, eight 4-bit codes a register, and decodes a line where it uses it,
/// once for all of the plane's rows.
///
/// # Assumptions
///
/// - The primary tile (and optional residual tile) carry codebook-packed words and per-row norms
///   readable through [`Tile::decoded`].
/// - When a residual tile is present, `line_count` passed to [`CodebookStepReader::read_step`] is
///   even, with the first half addressing the primary tile and the second half addressing the
///   residual tile, the same words read through the sign codebook under each row's residual
///   length.
///
/// # Guarantees
///
/// - Returns `1.0` from [`CodebookStepReader::per_tensor_scale`].
#[derive(CubeType, Clone)]
pub struct PackedCodebookStepReader {
    /// Primary codebook-packed operand tile.
    tile: Tile,
    /// Optional QJL residual sign-codebook tile sharing the same packed words and page table.
    fixup: ComptimeOption<Tile>,
}

/// One unit's part of the steps it has in flight ([`PackedCodebookStepReader`]).
#[derive(CubeType)]
pub struct PackedStepLines {
    /// Each step's lines, zeros for a step past the active ones.
    lines: Sequence<HeldLines>,
    /// The same words as the fix-up reads them, none without it.
    residuals: Sequence<HeldLines>,
}

#[cube]
impl PackedCodebookStepReader {
    /// Constructs a packed codebook step reader over `tile` and an optional QJL residual `fixup`.
    pub fn new(tile: Tile, fixup: ComptimeOption<Tile>) -> PackedCodebookStepReader {
        PackedCodebookStepReader { tile, fixup }
    }

    /// This reader, its codebooks read from copies in shared memory, which the cube's units
    /// fill together, synchronizing after each: what a cube takes once, before its walk.
    pub fn with_codebooks_staged(&self) -> PackedCodebookStepReader {
        PackedCodebookStepReader {
            tile: self.tile.with_codebook_staged(),
            fixup: self.fixup.clone().map(|fixup| fixup.with_codebook_staged()),
        }
    }
}

#[cube]
impl<N: Size> CodebookStepReader<N> for PackedCodebookStepReader {
    type Held = PackedStepLines;

    fn deal(&self) -> comptime_type!(LineDeal) {
        let qjl = self.fixup.is_some();
        comptime!(LineDeal::Runs {
            parts: 1 + usize::from(qjl)
        })
    }

    fn read_step(
        &self,
        step: &Region,
        walk: &StepWalk,
        #[comptime] line_count: usize,
        #[comptime] checked: bool,
    ) -> PackedStepLines {
        let qjl = self.fixup.is_some();
        let (teams, steps_in_flight) = comptime!((walk.team_count, walk.steps_in_flight_count));
        let units_per_step = comptime!(walk.units_per_step_count);
        let vector_lines = comptime!(line_count / (1 + usize::from(qjl)));
        let run = vector_lines.div_ceil(units_per_step);
        let end_line = (!vector_lines.is_multiple_of(units_per_step)).then_some(vector_lines);

        let codes = self.tile.at(step).decoded::<f32, N>();
        let first_step = step.origin(comptime!(walk.step_dim));
        let mut lines = Sequence::<HeldLines>::new();
        let mut residuals = Sequence::<HeldLines>::new();
        #[unroll]
        for c in 0..steps_in_flight {
            let at = c * teams + walk.team;
            let seen = if checked {
                ((first_step + at) as u32) < walk.active_step_count
            } else {
                true.runtime()
            };
            let held = codes.hold(at, walk.lane * run, run, seen, end_line);
            #[comptime]
            match &self.fixup {
                ComptimeOption::Some(fixup) => {
                    let signs = fixup.at(step).decoded::<f32, N>();
                    residuals.push(signs.hold_again(&held, at, seen));
                }
                ComptimeOption::None => {}
            }
            lines.push(held);
        }
        PackedStepLines { lines, residuals }
    }

    fn rows_met_together(&self, #[comptime] row_count: usize) -> comptime_type!(usize) {
        row_count
    }

    fn partial_dots<EA: Float>(
        &self,
        held: &PackedStepLines,
        queries: &Array<Vector<EA, N>>,
        #[comptime] first_row: usize,
        #[comptime] shape: HeldRows,
    ) -> Array<EA> {
        let qjl = self.fixup.is_some();
        let run = comptime!(shape.lines_per_unit / (1 + usize::from(qjl)));
        let (rows, steps_in_flight) = comptime!((shape.row_count, shape.steps_in_flight_count));
        let first_line = first_row * shape.lines_per_unit;
        let codes = self.tile.decoded::<f32, N>();
        let mut dots = Array::<EA>::new(rows * steps_in_flight);
        #[unroll]
        for c in 0..steps_in_flight {
            let scored =
                dots_of_run::<EA, N>(&codes, held.lines.index(c), queries, shape, first_line, run);
            #[unroll]
            for r in 0..rows {
                dots[r * steps_in_flight + c] = scored[r];
            }

            #[comptime]
            match &self.fixup {
                ComptimeOption::Some(fixup) => {
                    let signs = fixup.decoded::<f32, N>();
                    let fixed = dots_of_run::<EA, N>(
                        &signs,
                        held.residuals.index(c),
                        queries,
                        shape,
                        first_line + run,
                        run,
                    );
                    #[unroll]
                    for r in 0..rows {
                        dots[r * steps_in_flight + c] += fixed[r];
                    }
                }
                ComptimeOption::None => {}
            }
        }
        dots
    }

    fn add_weighted<EA: Float>(
        &self,
        held: &PackedStepLines,
        weights: &Array<EA>,
        corrections: &Array<EA>,
        sums: &mut Array<Vector<EA, N>>,
        #[comptime] shape: HeldRows,
    ) {
        let (rows, steps_in_flight) = comptime!((shape.row_count, shape.steps_in_flight_count));
        let lines_per_unit = shape.lines_per_unit;
        #[unroll]
        for r in 0..rows {
            #[unroll]
            for p in 0..lines_per_unit {
                sums[r * lines_per_unit + p] *= Vector::cast_from(corrections[r]);
            }
        }

        let codes = self.tile.decoded::<f32, N>();
        #[unroll]
        for c in 0..steps_in_flight {
            #[unroll]
            for p in 0..lines_per_unit {
                let line = Vector::<EA, N>::cast_from(codes.held_line(held.lines.index(c), p));
                #[unroll]
                for r in 0..rows {
                    let sum = r * lines_per_unit + p;
                    sums[sum] = fma(
                        line,
                        Vector::cast_from(weights[r * steps_in_flight + c]),
                        sums[sum],
                    );
                }
            }
        }
    }

    /// A packed cache is read under the norms it stores, and no scale besides.
    fn per_tensor_scale(&self) -> f32 {
        1.0
    }

    fn read_page_entry(&self, region: &Region) -> PageEntry {
        self.tile.read_page_entry(region)
    }

    /// The entry places the words only. The norms and the fix-up's residual lengths are scales the
    /// entry leaves alone: each of their reads looks its page up in the table.
    fn with_page_entry(&self, entry: &PageEntry) -> PackedCodebookStepReader {
        PackedCodebookStepReader {
            tile: self.tile.with_page_entry(entry),
            fixup: self.fixup.clone().map(|fixup| fixup.with_page_entry(entry)),
        }
    }

    fn at(&self, region: &Region) -> PackedCodebookStepReader {
        PackedCodebookStepReader {
            tile: self.tile.at(region),
            fixup: self.fixup.clone().map(|fixup| fixup.at(region)),
        }
    }
}

/// The dot of the `run` lines of one step `held`, looked up as `codes` reads them, with as many
/// lines of each row of `queries`, the first row's from `first_line` on.
#[cube]
fn dots_of_run<EA: Float, N: Size>(
    codes: &Decoded<f32, N>,
    held: &HeldLines,
    queries: &Array<Vector<EA, N>>,
    #[comptime] shape: HeldRows,
    #[comptime] first_line: usize,
    #[comptime] run: usize,
) -> Array<EA> {
    let (rows, lines_per_unit) = comptime!((shape.row_count, shape.lines_per_unit));
    let mut dots = Array::<EA>::new(rows);
    #[unroll]
    for r in 0..rows {
        dots[r] = EA::from_int(0);
    }
    #[unroll]
    for p in 0..run {
        let line = Vector::<EA, N>::cast_from(codes.held_line(held, p));
        #[unroll]
        for r in 0..rows {
            dots[r] += Monoid::reduce::<EA, N>(
                queries[first_line + r * lines_per_unit + p] * line,
                N::value(),
                Monoid::Sum,
            );
        }
    }
    dots
}
