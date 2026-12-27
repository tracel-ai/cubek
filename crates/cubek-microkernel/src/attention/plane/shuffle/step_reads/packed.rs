use crate::attention::S;
use crate::attention::plane::{HeldRows, LineDeal, StepReads, StepReadsExpand, StepWalk};
use cubecl::tile::kind::{Decoded, HeldLines};
use cubecl::tile::layout::PageEntry;
use cubecl::tile::{Monoid, Region, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// The keys or the values of a packed cache: codebook indices under each vector's norm. A unit
/// holds its lines as the words that store them, eight 4-bit codes a register, and looks a line up
/// where it uses it, once for all of the plane's rows; the norm multiplies what the lines are
/// summed into.
///
/// With the QJL fix-up, the keys' lines run twice the head dim: the first half the keys' tile,
/// the second the fix-up's, the same words read through the sign codebook under each key's
/// residual length. A query whose second half is its projection then scores both terms in one
/// dot.
///
/// A step's window holds one batch and one head, so a key is a row of it.
#[derive(CubeType, Clone)]
pub struct PackedStepReads {
    pub tile: Tile,
    pub fixup: ComptimeOption<Tile>,
}

/// One unit's part of the keys or the values it has in flight ([`PackedStepReads`]).
#[derive(CubeType)]
pub struct PackedStepLines {
    /// Each key's lines, the ones both halves of a key with a fix-up read.
    lines: Sequence<HeldLines>,
    /// Each key's norm, zero for a key past the attended ones.
    norms: Array<f32>,
    /// Each key's residual length, unset without the fix-up.
    residuals: Array<f32>,
}

#[cube]
impl PackedStepReads {
    /// These lines, their codebooks read from copies in shared memory, which the cube's units
    /// fill together, synchronizing after each: what a cube takes once, before its walk.
    pub fn with_codebooks_staged(&self) -> PackedStepReads {
        PackedStepReads {
            tile: self.tile.with_codebook_staged(),
            fixup: self.fixup.clone().map(|fixup| fixup.with_codebook_staged()),
        }
    }
}

#[cube]
impl<N: Size> StepReads<N> for PackedStepReads {
    type Held = PackedStepLines;

    fn deal(&self) -> comptime_type!(LineDeal) {
        let qjl = self.fixup.is_some();
        comptime!(LineDeal::Runs {
            parts: 1 + usize::from(qjl)
        })
    }

    fn load(
        &self,
        step: &Region,
        walk: &StepWalk,
        #[comptime] lines: usize,
        #[comptime] checked: bool,
    ) -> PackedStepLines {
        let qjl = self.fixup.is_some();
        let (teams, keys_in_flight) = comptime!((walk.teams, walk.keys_in_flight));
        let units_per_key = comptime!(walk.units_per_key);
        let vector_lines = comptime!(lines / (1 + usize::from(qjl)));
        let run = comptime!(vector_lines.div_ceil(units_per_key));
        let end_line =
            comptime!((!vector_lines.is_multiple_of(units_per_key)).then_some(vector_lines));

        let read = self.tile.at(step).decoded::<f32, N>();
        let first_key = step.origin(S);
        let mut held = Sequence::<HeldLines>::new();
        let mut norms = Array::<f32>::new(keys_in_flight);
        let mut residuals = Array::<f32>::new(keys_in_flight);
        #[unroll]
        for c in 0..keys_in_flight {
            let at = c * teams + walk.team;
            let seen = if checked {
                ((first_key + at) as u32) < walk.attended
            } else {
                true.runtime()
            };
            held.push(read.hold(at, walk.lane * run, run, seen, end_line));
            norms[c] = seen_row_scale::<N>(&read, at, seen);
            #[comptime]
            match &self.fixup {
                ComptimeOption::Some(fixup) => {
                    let fixup = fixup.at(step).decoded::<f32, N>();
                    residuals[c] = seen_row_scale::<N>(&fixup, at, seen);
                }
                ComptimeOption::None => {}
            }
        }
        PackedStepLines {
            lines: held,
            norms,
            residuals,
        }
    }

    fn rows_met_together(&self, #[comptime] rows: usize) -> comptime_type!(usize) {
        rows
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
        let (rows, keys_in_flight) = comptime!((shape.rows, shape.keys_in_flight));
        let first_line = comptime!(first_row * shape.lines_per_unit);
        let mut dots = Array::<EA>::new(rows * keys_in_flight);
        #[unroll]
        for c in 0..keys_in_flight {
            let lines = held.lines.index(c);
            let codes = self.tile.decoded::<f32, N>();
            let scored = dots_of_run::<EA, N>(&codes, lines, queries, shape, first_line, run);
            let norm = EA::cast_from(held.norms[c]);
            #[unroll]
            for r in 0..rows {
                dots[r * keys_in_flight + c] = scored[r] * norm;
            }

            #[comptime]
            match &self.fixup {
                ComptimeOption::Some(fixup) => {
                    let signs = fixup.decoded::<f32, N>();
                    let first_line = comptime!(first_line + run);
                    let fixed =
                        dots_of_run::<EA, N>(&signs, lines, queries, shape, first_line, run);
                    let residual = EA::cast_from(held.residuals[c]);
                    #[unroll]
                    for r in 0..rows {
                        dots[r * keys_in_flight + c] += fixed[r] * residual;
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
        let (rows, keys_in_flight) = comptime!((shape.rows, shape.keys_in_flight));
        let lines_per_unit = comptime!(shape.lines_per_unit);
        #[unroll]
        for r in 0..rows {
            #[unroll]
            for p in 0..lines_per_unit {
                sums[r * lines_per_unit + p] *= Vector::cast_from(corrections[r]);
            }
        }

        let codes = self.tile.decoded::<f32, N>();
        #[unroll]
        for c in 0..keys_in_flight {
            let norm = EA::cast_from(held.norms[c]);
            let mut scaled = Array::<EA>::new(rows);
            #[unroll]
            for r in 0..rows {
                scaled[r] = weights[r * keys_in_flight + c] * norm;
            }
            #[unroll]
            for p in 0..lines_per_unit {
                let line = Vector::<EA, N>::cast_from(codes.held_line(held.lines.index(c), p));
                #[unroll]
                for r in 0..rows {
                    let sum = r * lines_per_unit + p;
                    sums[sum] = fma(line, Vector::cast_from(scaled[r]), sums[sum]);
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
    fn with_page_entry(&self, entry: &PageEntry) -> PackedStepReads {
        PackedStepReads {
            tile: self.tile.with_page_entry(entry),
            fixup: self.fixup.clone().map(|fixup| fixup.with_page_entry(entry)),
        }
    }

    fn at(&self, region: &Region) -> PackedStepReads {
        PackedStepReads {
            tile: self.tile.at(region),
            fixup: self.fixup.clone().map(|fixup| fixup.at(region)),
        }
    }
}

/// The scale row `row` of `lines` lies under, zero where the row is not `seen`.
#[cube]
fn seen_row_scale<N: Size>(lines: &Decoded<f32, N>, row: usize, seen: bool) -> f32 {
    let mut scale = 0.0;
    if seen {
        scale = lines.row_scale_unchecked(row);
    }
    scale
}

/// The dot of the `run` lines of one key `held`, looked up as `codes` reads them, with as many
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
    let (rows, lines_per_unit) = comptime!((shape.rows, shape.lines_per_unit));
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
