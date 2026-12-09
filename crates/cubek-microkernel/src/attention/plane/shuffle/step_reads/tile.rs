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
    pub fn new(operand: &Tile) -> TileStepReads<E> {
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
        let read = window.flat::<E, N>();

        let first_key = step.origin(S);
        let (teams, keys_in_flight) = comptime!((walk.teams, walk.keys_in_flight));
        let units_per_key = comptime!(walk.units_per_key);
        let per_key = lines.div_ceil(units_per_key);
        let whole_rows = comptime!(lines.is_multiple_of(units_per_key));

        let mut loaded = Array::<Vector<E, N>>::new(keys_in_flight * per_key);
        if comptime!(!checked && whole_rows) {
            #[unroll]
            for c in 0..keys_in_flight {
                let at = c * teams + walk.team;
                #[unroll]
                for p in 0..per_key {
                    let line = walk.lane + p * units_per_key;
                    loaded[c * per_key + p] = read.read(at * lines + line);
                }
            }
        } else {
            #[unroll]
            for c in 0..keys_in_flight {
                let at = c * teams + walk.team;
                let seen = ((first_key + at) as u32) < walk.attended;
                #[unroll]
                for p in 0..per_key {
                    let line = walk.lane + p * units_per_key;
                    let active = if comptime!(checked) {
                        line_active(line, lines, units_per_key, seen)
                    } else {
                        line < lines
                    };
                    let value = if active {
                        read.read(at * lines + line)
                    } else {
                        Vector::<E, N>::cast_from(0u32)
                    };

                    loaded[c * per_key + p] = value;
                }
            }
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

/// Whether `line` is within `lines` and its key is `seen`, folding away the line bound at
/// compile time when `units_per_key` divides `lines`.
#[cube]
fn line_active(
    line: usize,
    #[comptime] lines: usize,
    #[comptime] units_per_key: usize,
    seen: bool,
) -> bool {
    if lines.is_multiple_of(units_per_key) {
        seen
    } else {
        line < lines && seen
    }
}
