use crate::attention::S;
use crate::attention::plane::{StepReads, StepReadsExpand, StepWalk};
use cubecl::tile::kind::Decoded;
use cubecl::tile::layout::PageEntry;
use cubecl::tile::{Region, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// The keys or the values of a packed cache, read as lines, decoding as they are read
/// ([`Tile::decoded`]): each operand's codebook indices, under its norms.
///
/// With the QJL fix-up, the keys' lines run twice the head dim: the first half the keys' tile,
/// the second the fix-up's, the same words read through the sign codebook under each key's
/// residual length. A query whose second half is its projection then scores both terms in one
/// dot.
///
/// A step's window holds one batch and one head, so a key is a row of it, read a line at a time:
/// the row's address and norm are computed once for all its lines. A line is read only where it
/// lies in the head dim and its key is attended, so the decoded read skips the bounds test it
/// would repeat.
#[derive(CubeType, Clone)]
pub struct PackedStepReads {
    pub tile: Tile,
    pub fixup: ComptimeOption<Tile>,
}

#[cube]
impl PackedStepReads {
    /// The fix-up's window at `step`. Without a fix-up, the operand's `window` stands in for it,
    /// and is never read through it.
    fn fixup_at(&self, step: &Region, window: &Tile) -> Tile {
        if comptime!(self.fixup.is_some()) {
            self.fixup.clone().unwrap().at(step)
        } else {
            window.clone()
        }
    }
}

#[cube]
impl<N: Size> StepReads<N> for PackedStepReads {
    type Element = f32;

    fn load(
        &self,
        step: &Region,
        walk: &StepWalk,
        #[comptime] lines: usize,
        #[comptime] checked: bool,
    ) -> Array<Vector<f32, N>> {
        let qjl = self.fixup.is_some();
        let window = self.tile.at(step);

        let fixup = self.fixup_at(step, &window);

        let (read, fixup) = (window.decoded::<f32, N>(), fixup.decoded::<f32, N>());
        let half = comptime!(match qjl {
            true => lines / 2,
            false => lines,
        });

        // Where the units' lines tile the row exactly, every line a unit takes lies in it, and
        // only keys need testing.
        let units_per_key = comptime!(walk.units_per_key);
        let whole_rows = lines.is_multiple_of(units_per_key);

        let per_key = lines.div_ceil(units_per_key);
        let keys_in_flight = comptime!(walk.keys_in_flight);
        let mut loaded = Array::<Vector<f32, N>>::new(keys_in_flight * per_key);

        // Attended keys need no test, and a branch per read would have each read wait on the
        // one before. `!checked` is the caller's word that the keys are attended.
        if comptime!(whole_rows) && (comptime!(!checked) || walk.attends_team_keys(step.origin(S)))
        {
            load_packed_unchecked::<N>(&mut loaded, &read, &fixup, walk, lines, half, qjl);
        } else {
            load_packed_keys::<N>(
                &mut loaded,
                &read,
                &fixup,
                step.origin(S),
                walk,
                lines,
                half,
                qjl,
                whole_rows,
                checked,
            );
        }

        loaded
    }

    /// A packed cache is read under the norms it stores, and no scale besides.
    fn per_tensor_scale(&self) -> f32 {
        1.0
    }

    fn read_page_entry(&self, region: &Region) -> PageEntry {
        self.tile.read_page_entry(region)
    }

    /// The entry places the words only, the keys' and the fix-up's, which are the keys' words
    /// read through the same table. The norms and the fix-up's residual lengths are scales the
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

/// Unchecked straight-line load of all team lines, for whole rows of attended keys.
#[cube]
fn load_packed_unchecked<N: Size>(
    loaded: &mut Array<Vector<f32, N>>,
    read: &Decoded<f32, N>,
    fixup: &Decoded<f32, N>,
    walk: &StepWalk,
    #[comptime] lines: usize,
    #[comptime] half: usize,
    #[comptime] qjl: bool,
) {
    let (teams, keys_in_flight) = comptime!((walk.teams, walk.keys_in_flight));
    let units_per_key = comptime!(walk.units_per_key);
    let per_key = lines.div_ceil(units_per_key);

    #[unroll]
    for c in 0..keys_in_flight {
        let at = c * teams + walk.team;
        #[unroll]
        for p in 0..per_key {
            let line = walk.lane + p * units_per_key;
            loaded[c * per_key + p] = read_packed_line::<N>(read, fixup, at, line, half, qjl);
        }
    }
}

/// Load of team lines testing each key once, around all its lines: lines past `lines` read zero,
/// and keys past `walk.attended` when `checked`.
#[cube]
fn load_packed_keys<N: Size>(
    loaded: &mut Array<Vector<f32, N>>,
    read: &Decoded<f32, N>,
    fixup: &Decoded<f32, N>,
    first_key: usize,
    walk: &StepWalk,
    #[comptime] lines: usize,
    #[comptime] half: usize,
    #[comptime] qjl: bool,
    #[comptime] whole_rows: bool,
    #[comptime] checked: bool,
) {
    let (teams, keys_in_flight) = comptime!((walk.teams, walk.keys_in_flight));
    let units_per_key = comptime!(walk.units_per_key);
    let per_key = lines.div_ceil(units_per_key);

    #[unroll]
    for c in 0..keys_in_flight {
        let at = c * teams + walk.team;
        #[unroll]
        for p in 0..per_key {
            loaded[c * per_key + p] = Vector::<f32, N>::cast_from(0u32);
        }
        if !comptime!(checked) || ((first_key + at) as u32) < walk.attended {
            load_packed_key::<N>(
                loaded,
                c * per_key,
                read,
                fixup,
                at,
                walk,
                lines,
                half,
                qjl,
                whole_rows,
            );
        }
    }
}

/// Load every active line of key `at` into `loaded[base..]`.
#[cube]
fn load_packed_key<N: Size>(
    loaded: &mut Array<Vector<f32, N>>,
    #[comptime] base: usize,
    read: &Decoded<f32, N>,
    fixup: &Decoded<f32, N>,
    at: usize,
    walk: &StepWalk,
    #[comptime] lines: usize,
    #[comptime] half: usize,
    #[comptime] qjl: bool,
    #[comptime] whole_rows: bool,
) {
    let units_per_key = comptime!(walk.units_per_key);
    let per_key = lines.div_ceil(units_per_key);
    #[unroll]
    for p in 0..per_key {
        let line = walk.lane + p * units_per_key;
        if whole_rows || line < lines {
            loaded[base + p] = read_packed_line::<N>(read, fixup, at, line, half, qjl);
        }
    }
}

/// Read one decoded line for key `at`, dispatching to the QJL fix-up half when `qjl` is enabled.
#[cube]
fn read_packed_line<N: Size>(
    read: &Decoded<f32, N>,
    fixup: &Decoded<f32, N>,
    at: usize,
    line: usize,
    #[comptime] half: usize,
    #[comptime] qjl: bool,
) -> Vector<f32, N> {
    if qjl {
        read_qjl_line::<N>(read, fixup, at, line, half)
    } else {
        read.read_unchecked(at, line)
    }
}

/// Read either the base key line (`line < half`) or its QJL fix-up line (`line >= half`).
#[cube]
fn read_qjl_line<N: Size>(
    read: &Decoded<f32, N>,
    fixup: &Decoded<f32, N>,
    at: usize,
    line: usize,
    #[comptime] half: usize,
) -> Vector<f32, N> {
    if line < half {
        read.read_unchecked(at, line)
    } else {
        fixup.read_unchecked(at, line - half)
    }
}
