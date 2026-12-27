use crate::attention::S;
use crate::attention::plane::{HeldRows, LineDeal, StepReads, StepReadsExpand, StepWalk};
use core::marker::PhantomData;
use cubecl::tile::layout::PageEntry;
use cubecl::tile::{Monoid, Region, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// A float operand's lines, read where they lie through its tile, at `E`, the element it holds,
/// without the per-tensor scale it is stored under.
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct TileStepReads<E: Float> {
    /// The operand, its per-tensor scale taken out.
    pub tile: Tile,
    /// The per-tensor scale taken out of the operand, read once: `1` where it is stored under
    /// none.
    pub scale: f32,
    #[cube(comptime)]
    pub element: PhantomData<E>,
}

#[cube]
impl<E: Float> TileStepReads<E> {
    /// `operand`'s lines, the scale it is stored under over the whole tensor taken out of it and
    /// read once, for the sums its lines enter, held in the units' own registers, to take on
    /// ([`StepReads::per_tensor_scale`]). A scale that varies along a dimension stays on the
    /// operand, which a flat read refuses.
    pub fn from_tile(operand: &Tile) -> TileStepReads<E> {
        let (tile, scale) = operand.factor();
        TileStepReads::<E> {
            tile,
            scale: scale.whole(),
            element: PhantomData,
        }
    }
}

#[cube]
impl<E: Float, N: Size> StepReads<N> for TileStepReads<E> {
    type Held = Array<Vector<E, N>>;

    fn deal(&self) -> comptime_type!(LineDeal) {
        comptime!(LineDeal::InTurn)
    }

    fn load(
        &self,
        step: &Region,
        walk: &StepWalk,
        #[comptime] lines: usize,
        #[comptime] checked: bool,
    ) -> Array<Vector<E, N>> {
        let window = self.tile.at(step);
        let units_per_key = comptime!(walk.units_per_key);
        let whole_rows = lines.is_multiple_of(units_per_key);

        if !checked && whole_rows {
            // Hot path: caller's `!checked` assumption guarantees every key is `< walk.attended`
            // and `whole_rows` guarantees every lane's `line < lines`, so bounds checks are skipped.
            load_tile_unchecked::<E, N>(&window, walk, lines)
        } else {
            load_tile_checked::<E, N>(&window, step.origin(S), walk, lines, checked)
        }
    }

    fn rows_met_together(&self, #[comptime] _rows: usize) -> comptime_type!(usize) {
        1usize
    }

    fn partial_dots<EA: Float>(
        &self,
        held: &Array<Vector<E, N>>,
        queries: &Array<Vector<EA, N>>,
        #[comptime] first_row: usize,
        #[comptime] shape: HeldRows,
    ) -> Array<EA> {
        let (rows, keys_in_flight) = comptime!((shape.rows, shape.keys_in_flight));
        let lines_per_unit = comptime!(shape.lines_per_unit);
        let mut dots = Array::<EA>::new(rows * keys_in_flight);
        #[unroll]
        for r in 0..rows {
            #[unroll]
            for c in 0..keys_in_flight {
                let mut dot = EA::from_int(0);
                #[unroll]
                for p in 0..lines_per_unit {
                    dot += Monoid::reduce::<EA, N>(
                        queries[(first_row + r) * lines_per_unit + p]
                            * Vector::cast_from(held[c * lines_per_unit + p]),
                        N::value(),
                        Monoid::Sum,
                    );
                }
                dots[r * keys_in_flight + c] = dot;
            }
        }
        dots
    }

    fn add_weighted<EA: Float>(
        &self,
        held: &Array<Vector<E, N>>,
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
                let mut line = sums[r * lines_per_unit + p] * Vector::cast_from(corrections[r]);
                #[unroll]
                for c in 0..keys_in_flight {
                    line += Vector::<EA, N>::cast_from(held[c * lines_per_unit + p])
                        * Vector::cast_from(weights[r * keys_in_flight + c]);
                }
                sums[r * lines_per_unit + p] = line;
            }
        }
    }

    fn per_tensor_scale(&self) -> f32 {
        self.scale
    }

    fn at(&self, region: &Region) -> TileStepReads<E> {
        TileStepReads::<E> {
            tile: self.tile.at(region),
            scale: self.scale,
            element: PhantomData,
        }
    }

    fn read_page_entry(&self, region: &Region) -> PageEntry {
        self.tile.read_page_entry(region)
    }

    fn with_page_entry(&self, entry: &PageEntry) -> TileStepReads<E> {
        TileStepReads::<E> {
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
    #[comptime] lines: usize,
) -> Array<Vector<E, N>> {
    let read = window.flat::<E, N>();
    let (teams, keys_in_flight) = comptime!((walk.teams, walk.keys_in_flight));
    let units_per_key = comptime!(walk.units_per_key);
    let per_key = lines.div_ceil(units_per_key);

    let mut loaded = Array::<Vector<E, N>>::new(keys_in_flight * per_key);
    #[unroll]
    for c in 0..keys_in_flight {
        let at = c * teams + walk.team;
        #[unroll]
        for p in 0..per_key {
            let line = walk.lane + p * units_per_key;
            loaded[c * per_key + p] = read.read(at * lines + line);
        }
    }
    loaded
}

/// Checked load of team lines in `window`, zeroing lines past `lines` (and keys past
/// `walk.attended` when `checked`).
#[cube]
fn load_tile_checked<E: Float, N: Size>(
    window: &Tile,
    first_key: usize,
    walk: &StepWalk,
    #[comptime] lines: usize,
    #[comptime] checked: bool,
) -> Array<Vector<E, N>> {
    let read = window.flat::<E, N>();
    let (teams, keys_in_flight) = comptime!((walk.teams, walk.keys_in_flight));
    let units_per_key = comptime!(walk.units_per_key);
    let per_key = lines.div_ceil(units_per_key);

    let mut loaded = Array::<Vector<E, N>>::new(keys_in_flight * per_key);
    #[unroll]
    for c in 0..keys_in_flight {
        let at = c * teams + walk.team;
        let seen = ((first_key + at) as u32) < walk.attended;
        #[unroll]
        for p in 0..per_key {
            let line = walk.lane + p * units_per_key;
            let active = line_active(line, lines, units_per_key, seen, checked);
            loaded[c * per_key + p] = if active {
                read.read(at * lines + line)
            } else {
                Vector::<E, N>::cast_from(0u32)
            };
        }
    }
    loaded
}

/// Whether `line` is within `lines` and (when `checked`) its key is `seen`, folding away each
/// bound at compile time when guaranteed.
#[cube]
fn line_active(
    line: usize,
    #[comptime] lines: usize,
    #[comptime] units_per_key: usize,
    seen: bool,
    #[comptime] checked: bool,
) -> bool {
    match (checked, lines.is_multiple_of(units_per_key)) {
        (true, true) => seen,
        (true, false) => line < lines && seen,
        (false, true) => true,
        (false, false) => line < lines,
    }
}
