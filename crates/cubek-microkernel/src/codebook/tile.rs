use crate::codebook::base::lines_per_row;
use crate::codebook::{CodebookStepReader, CodebookStepReaderExpand, HeldRows, LineDeal, StepWalk};
use core::marker::PhantomData;
use cubecl::tile::layout::PageEntry;
use cubecl::tile::{Monoid, Region, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// Dense floating-point tile reader that factors out any whole-tensor scale once and reads vector
/// lines directly from the underlying [`Tile`].
///
/// # Assumptions
///
/// - The wrapped [`Tile`] holds elements of type `E` with at most a whole-tensor scale.
///
/// # Guarantees
///
/// - Implements [`CodebookStepReader`] without intermediate staging.
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct TileStepReader<E: Float> {
    /// Operand tile with its whole-tensor scale factored out.
    tile: Tile,
    /// Whole-tensor scale factored out of `tile`, or `1.0` when unscaled.
    scale: f32,
    #[cube(comptime)]
    element: PhantomData<E>,
}

#[cube]
impl<E: Float> TileStepReader<E> {
    /// Constructs a reader over `operand`, factoring out any whole-tensor scale so callers can
    /// fold it once into register accumulators via [`CodebookStepReader::per_tensor_scale`].
    pub fn from_tile(operand: &Tile) -> TileStepReader<E> {
        let (tile, scale) = operand.factor();
        TileStepReader::<E> {
            tile,
            scale: scale.whole(),
            element: PhantomData,
        }
    }
}

#[cube]
impl<E: Float, N: Size> CodebookStepReader<N> for TileStepReader<E> {
    type Held = Array<Vector<E, N>>;

    fn deal(&self) -> comptime_type!(LineDeal) {
        comptime!(LineDeal::InTurn)
    }

    fn read_step(
        &self,
        step: &Region,
        walk: &StepWalk,
        #[comptime] checked: bool,
    ) -> Array<Vector<E, N>> {
        let window = self.tile.at(step);
        let line_count = lines_per_row::<N>(&self.tile);
        let units_per_step = comptime!(walk.units_per_step_count);
        let whole_rows = comptime!(line_count.is_multiple_of(units_per_step));

        if !checked && whole_rows {
            // Hot path: caller's `!checked` assumption guarantees every step is
            // `< walk.active_step_count` and `whole_rows` guarantees every lane's
            // `line < line_count`, so bounds checks are skipped.
            load_tile_unchecked::<E, N>(&window, walk, line_count)
        } else {
            load_tile_checked::<E, N>(
                &window,
                step.origin(comptime!(walk.step_dim)),
                walk,
                line_count,
                checked,
            )
        }
    }

    fn rows_met_together(&self, #[comptime] _row_count: usize) -> comptime_type!(usize) {
        1usize
    }

    fn partial_dots<EA: Float>(
        &self,
        held: &Array<Vector<E, N>>,
        queries: &HeldRows<EA, N>,
        walk: &StepWalk,
        #[comptime] first_row: usize,
        #[comptime] met_row_count: usize,
    ) -> Array<EA> {
        let (rows, steps_in_flight) = comptime!((queries.rows, walk.steps_in_flight_count));
        let lines_per_unit = rows.lines_per_unit();
        let mut dots = Array::<EA>::new(met_row_count * steps_in_flight);
        #[unroll]
        for r in 0..met_row_count {
            #[unroll]
            for c in 0..steps_in_flight {
                let mut dot = Monoid::identity::<EA>(Monoid::Sum);
                #[unroll]
                for p in 0..lines_per_unit {
                    let products = Monoid::Prod.combine::<Vector<EA, N>>(
                        queries.lines[(first_row + r) * lines_per_unit + p],
                        Vector::cast_from(held[c * lines_per_unit + p]),
                    );
                    let of_line = Monoid::reduce::<EA, N>(products, N::value(), Monoid::Sum);
                    dot = Monoid::Sum.combine::<EA>(dot, of_line);
                }
                dots[r * steps_in_flight + c] = dot;
            }
        }
        dots
    }

    fn add_weighted<EA: Float>(
        &self,
        held: &Array<Vector<E, N>>,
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
                let mut line = Monoid::Prod
                    .combine::<Vector<EA, N>>(sums.lines[sum], Vector::cast_from(corrections[r]));
                #[unroll]
                for c in 0..steps_in_flight {
                    let weighted = Monoid::Prod.combine::<Vector<EA, N>>(
                        Vector::cast_from(held[c * lines_per_unit + p]),
                        Vector::cast_from(weights[r * steps_in_flight + c]),
                    );
                    line = Monoid::Sum.combine::<Vector<EA, N>>(line, weighted);
                }
                sums.lines[sum] = line;
            }
        }
    }

    fn per_tensor_scale(&self) -> f32 {
        self.scale
    }

    fn at(&self, region: &Region) -> TileStepReader<E> {
        TileStepReader::<E> {
            tile: self.tile.at(region),
            scale: self.scale,
            element: PhantomData,
        }
    }

    fn read_page_entry(&self, region: &Region) -> PageEntry {
        self.tile.read_page_entry(region)
    }

    fn with_page_entry(&self, entry: &PageEntry) -> TileStepReader<E> {
        TileStepReader::<E> {
            tile: self.tile.with_page_entry(entry),
            scale: self.scale,
            element: PhantomData,
        }
    }
}

/// Unchecked straight-line load of all team lines in `window` when `!checked && whole_rows`.
#[cube]
fn load_tile_unchecked<E: Float, N: Size>(
    window: &Tile,
    walk: &StepWalk,
    #[comptime] line_count: usize,
) -> Array<Vector<E, N>> {
    let read = window.flat::<E, N>();
    let (teams, steps_in_flight) = comptime!((walk.team_count, walk.steps_in_flight_count));
    let units_per_step = comptime!(walk.units_per_step_count);
    let per_step = line_count.div_ceil(units_per_step);

    let mut loaded = Array::<Vector<E, N>>::new(steps_in_flight * per_step);
    #[unroll]
    for c in 0..steps_in_flight {
        let at = c * teams + walk.team;
        #[unroll]
        for p in 0..per_step {
            let line = walk.lane + p * units_per_step;
            loaded[c * per_step + p] = read.read(at * line_count + line);
        }
    }
    loaded
}

/// Checked load of team lines in `window`, zeroing lines past `line_count` (and steps past
/// `walk.active_step_count` when `checked`).
#[cube]
fn load_tile_checked<E: Float, N: Size>(
    window: &Tile,
    first_step: usize,
    walk: &StepWalk,
    #[comptime] line_count: usize,
    #[comptime] checked: bool,
) -> Array<Vector<E, N>> {
    let read = window.flat::<E, N>();
    let (teams, steps_in_flight) = comptime!((walk.team_count, walk.steps_in_flight_count));
    let units_per_step = comptime!(walk.units_per_step_count);
    let per_step = line_count.div_ceil(units_per_step);

    let mut loaded = Array::<Vector<E, N>>::new(steps_in_flight * per_step);
    #[unroll]
    for c in 0..steps_in_flight {
        let at = c * teams + walk.team;
        let seen = ((first_step + at) as u32) < walk.active_step_count;
        #[unroll]
        for p in 0..per_step {
            let line = walk.lane + p * units_per_step;
            let active = line_active(line, line_count, units_per_step, seen, checked);
            loaded[c * per_step + p] = if active {
                read.read(at * line_count + line)
            } else {
                Vector::<E, N>::cast_from(0u32)
            };
        }
    }
    loaded
}

/// Whether `line` is within `line_count` and (when `checked`) its step is `seen`, folding away
/// each bound at compile time when guaranteed.
#[cube]
fn line_active(
    line: usize,
    #[comptime] line_count: usize,
    #[comptime] units_per_step: usize,
    seen: bool,
    #[comptime] checked: bool,
) -> bool {
    match (checked, line_count.is_multiple_of(units_per_step)) {
        (true, true) => seen,
        (true, false) => line < line_count && seen,
        (false, true) => true,
        (false, false) => line < line_count,
    }
}
