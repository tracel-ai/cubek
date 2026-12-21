use crate::attention::S;
use crate::attention::plane::{StepReads, StepReadsExpand, StepWalk};
use core::marker::PhantomData;
use cubecl::tile::layout::PageEntry;
use cubecl::tile::{Region, Tile};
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
    type Element = E;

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

        let per_key = lines.div_ceil(units_per_key);
        let keys_in_flight = comptime!(walk.keys_in_flight);
        let mut loaded = Array::<Vector<E, N>>::new(keys_in_flight * per_key);

        // Whole rows of attended keys need no test, and a branch per read would have each read
        // wait on the one before. `!checked` is the caller's word that the keys are attended.
        if comptime!(whole_rows) && (comptime!(!checked) || walk.attends_team_keys(step.origin(S)))
        {
            load_tile_unchecked::<E, N>(&mut loaded, &window, walk, lines);
        } else {
            load_tile_keys::<E, N>(
                &mut loaded,
                &window,
                step.origin(S),
                walk,
                lines,
                whole_rows,
                checked,
            );
        }

        loaded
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

/// Unchecked straight-line load of all team lines in `window`, for whole rows of attended keys.
#[cube]
fn load_tile_unchecked<E: Float, N: Size>(
    loaded: &mut Array<Vector<E, N>>,
    window: &Tile,
    walk: &StepWalk,
    #[comptime] lines: usize,
) {
    let read = window.flat::<E, N>();
    let (teams, keys_in_flight) = comptime!((walk.teams, walk.keys_in_flight));
    let units_per_key = comptime!(walk.units_per_key);
    let per_key = lines.div_ceil(units_per_key);

    #[unroll]
    for c in 0..keys_in_flight {
        let at = c * teams + walk.team;
        #[unroll]
        for p in 0..per_key {
            let line = walk.lane + p * units_per_key;
            loaded[c * per_key + p] = read.read(at * lines + line);
        }
    }
}

/// Load of team lines in `window` testing each key once, around all its lines: lines past `lines`
/// read zero, and keys past `walk.attended` when `checked`.
#[cube]
fn load_tile_keys<E: Float, N: Size>(
    loaded: &mut Array<Vector<E, N>>,
    window: &Tile,
    first_key: usize,
    walk: &StepWalk,
    #[comptime] lines: usize,
    #[comptime] whole_rows: bool,
    #[comptime] checked: bool,
) {
    let (teams, keys_in_flight) = comptime!((walk.teams, walk.keys_in_flight));
    let per_key = lines.div_ceil(comptime!(walk.units_per_key));

    #[unroll]
    for c in 0..keys_in_flight {
        let at = c * teams + walk.team;
        #[unroll]
        for p in 0..per_key {
            loaded[c * per_key + p] = Vector::<E, N>::cast_from(0u32);
        }
        if !comptime!(checked) || ((first_key + at) as u32) < walk.attended {
            load_tile_key::<E, N>(loaded, c * per_key, window, at, walk, lines, whole_rows);
        }
    }
}

/// Load every active line of key `at` into `loaded[base..]`.
#[cube]
fn load_tile_key<E: Float, N: Size>(
    loaded: &mut Array<Vector<E, N>>,
    #[comptime] base: usize,
    window: &Tile,
    at: usize,
    walk: &StepWalk,
    #[comptime] lines: usize,
    #[comptime] whole_rows: bool,
) {
    let read = window.flat::<E, N>();
    let units_per_key = comptime!(walk.units_per_key);
    let per_key = lines.div_ceil(units_per_key);
    #[unroll]
    for p in 0..per_key {
        let line = walk.lane + p * units_per_key;
        if whole_rows || line < lines {
            loaded[base + p] = read.read(at * lines + line);
        }
    }
}
