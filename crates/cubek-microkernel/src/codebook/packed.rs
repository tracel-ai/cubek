use crate::codebook::base::lines_per_row;
use crate::codebook::{
    CodebookResidency, CodebookStepReader, CodebookStepReaderExpand, HeldRows, LineDeal, StepWalk,
};
use cubecl::tile::kind::{Decoded, HeldLines};
use cubecl::tile::layout::PageEntry;
use cubecl::tile::{Monoid, Region, Semiring, Tile};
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
/// - When a residual tile is present, a row of the primary tile's space is an even number of
///   lines, the first half addressing the primary tile and the second half addressing the
///   residual tile, the same words read through the sign codebook under each row's residual
///   length.
///
/// # Guarantees
///
/// - Returns `1.0` from [`CodebookStepReader::per_tensor_scale`].
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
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

    /// This reader, its codebooks read from `residency`: what a cube takes once, before its walk.
    /// Its units synchronize after each copy they fill.
    pub fn with_codebooks_in(
        &self,
        #[comptime] residency: CodebookResidency,
    ) -> PackedCodebookStepReader {
        match residency {
            CodebookResidency::Global => self.clone(),
            CodebookResidency::Shared => PackedCodebookStepReader {
                tile: self.tile.with_codebook_staged(),
                fixup: self.fixup.clone().map(|fixup| fixup.with_codebook_staged()),
            },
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
        #[comptime] checked: bool,
    ) -> PackedStepLines {
        let qjl = self.fixup.is_some();
        let row_lines = lines_per_row::<N>(&self.tile);
        let (teams, steps_in_flight) = comptime!((walk.team_count, walk.steps_in_flight_count));
        let units_per_step = comptime!(walk.units_per_step_count);
        let vector_lines = comptime!(row_lines / (1 + usize::from(qjl)));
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
        queries: &HeldRows<EA, N>,
        walk: &StepWalk,
        #[comptime] first_row: usize,
        #[comptime] met_row_count: usize,
    ) -> Array<EA> {
        let steps_in_flight = comptime!(walk.steps_in_flight_count);
        let codes = self.tile.decoded::<f32, N>();
        let mut dots = Array::<EA>::new(met_row_count * steps_in_flight);
        #[unroll]
        for c in 0..steps_in_flight {
            let scored = dots_of_part::<EA, N>(
                &codes,
                held.lines.index(c),
                queries,
                0usize,
                first_row,
                met_row_count,
            );
            #[unroll]
            for r in 0..met_row_count {
                dots[r * steps_in_flight + c] = scored[r];
            }

            #[comptime]
            match &self.fixup {
                ComptimeOption::Some(fixup) => {
                    let signs = fixup.decoded::<f32, N>();
                    let fixed = dots_of_part::<EA, N>(
                        &signs,
                        held.residuals.index(c),
                        queries,
                        1usize,
                        first_row,
                        met_row_count,
                    );
                    #[unroll]
                    for r in 0..met_row_count {
                        let dot = r * steps_in_flight + c;
                        dots[dot] = Monoid::Sum.combine::<EA>(dots[dot], fixed[r]);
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
        sums: &mut HeldRows<EA, N>,
        walk: &StepWalk,
    ) {
        let (rows, steps_in_flight) = comptime!((sums.rows, walk.steps_in_flight_count));
        let lines_per_unit = rows.lines_per_unit();
        #[unroll]
        for r in 0..rows.row_count {
            #[unroll]
            for p in 0..lines_per_unit {
                let sum = r * lines_per_unit + p;
                sums.lines[sum] = Monoid::Prod
                    .combine::<Vector<EA, N>>(sums.lines[sum], Vector::cast_from(corrections[r]));
            }
        }

        let codes = self.tile.decoded::<f32, N>();
        #[unroll]
        for c in 0..steps_in_flight {
            #[unroll]
            for p in 0..lines_per_unit {
                let line = Vector::<EA, N>::cast_from(codes.held_line(held.lines.index(c), p));
                #[unroll]
                for r in 0..rows.row_count {
                    let sum = r * lines_per_unit + p;
                    sums.lines[sum] = Semiring::SumProd.step::<Vector<EA, N>>(
                        line,
                        Vector::cast_from(weights[r * steps_in_flight + c]),
                        sums.lines[sum],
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

/// The dot of one step's lines `held`, looked up as `codes` reads them, with part `part` of each of
/// the `met_row_count` rows of `queries` from `first_row` on.
#[cube]
fn dots_of_part<EA: Float, N: Size>(
    codes: &Decoded<f32, N>,
    held: &HeldLines,
    queries: &HeldRows<EA, N>,
    #[comptime] part: usize,
    #[comptime] first_row: usize,
    #[comptime] met_row_count: usize,
) -> Array<EA> {
    let rows = comptime!(queries.rows);
    let (run, lines_per_unit) = comptime!((rows.run_line_count(), rows.lines_per_unit()));
    let mut dots = Array::<EA>::new(met_row_count);
    #[unroll]
    for r in 0..met_row_count {
        dots[r] = Monoid::identity::<EA>(Monoid::Sum);
    }
    #[unroll]
    for p in 0..run {
        let line = Vector::<EA, N>::cast_from(codes.held_line(held, p));
        #[unroll]
        for r in 0..met_row_count {
            let query = queries.lines[(first_row + r) * lines_per_unit + part * run + p];
            let products = Monoid::Prod.combine::<Vector<EA, N>>(query, line);
            let dot = Monoid::reduce::<EA, N>(products, N::value(), Monoid::Sum);
            dots[r] = Monoid::Sum.combine::<EA>(dots[r], dot);
        }
    }
    dots
}
