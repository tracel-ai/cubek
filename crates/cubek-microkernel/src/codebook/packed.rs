use crate::codebook::{CodebookStepReader, CodebookStepReaderExpand, StepWalk};
use cubecl::tile::kind::Decoded;
use cubecl::tile::layout::PageEntry;
use cubecl::tile::{Region, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// Step reader that decodes packed codebook words on the fly via [`Tile::decoded`], with an
/// optional QJL sign-codebook residual tile appended as the second half of each row.
///
/// # Assumptions
///
/// - The primary tile (and optional residual tile) carry codebook-packed words and per-row norms
///   readable through [`Tile::decoded`].
/// - When a residual tile is present, `line_count` passed to [`CodebookStepReader::read_step`] is
///   even, with the first half addressing the primary tile and the second half addressing the
///   residual tile.
///
/// # Guarantees
///
/// - Decodes each active line into `f32` under its row norm and returns `1.0` from
///   [`CodebookStepReader::per_tensor_scale`].
#[derive(CubeType, Clone)]
pub struct PackedCodebookStepReader {
    /// Primary codebook-packed operand tile.
    tile: Tile,
    /// Optional QJL residual sign-codebook tile sharing the same packed words and page table.
    fixup: ComptimeOption<Tile>,
}

#[cube]
impl PackedCodebookStepReader {
    /// Constructs a packed codebook step reader over `tile` and an optional QJL residual `fixup`.
    pub fn new(tile: Tile, fixup: ComptimeOption<Tile>) -> PackedCodebookStepReader {
        PackedCodebookStepReader { tile, fixup }
    }
}

#[cube]
impl<N: Size> CodebookStepReader<N> for PackedCodebookStepReader {
    type Element = f32;

    fn read_step(
        &self,
        step: &Region,
        walk: &StepWalk,
        #[comptime] line_count: usize,
        #[comptime] checked: bool,
    ) -> Array<Vector<f32, N>> {
        let qjl = self.fixup.is_some();
        let window = self.tile.at(step);
        let fixup = resolve_fixup(&window, &self.fixup, step, qjl);

        let (read, fixup) = (window.decoded::<f32, N>(), fixup.decoded::<f32, N>());
        let half = comptime!(match qjl {
            true => line_count / 2,
            false => line_count,
        });

        // Where the units' lines tile the row exactly, every line a unit takes lies in it: only
        // the step is tested, once, and a step's lines are read in one block, sharing its row.
        let units_per_step = comptime!(walk.units_per_step_count);
        let whole_rows = line_count.is_multiple_of(units_per_step);

        if !checked && whole_rows {
            // Hot path: caller's `!checked` assumption guarantees every step is
            // `< walk.active_step_count` and `whole_rows` guarantees every lane's
            // `line < line_count`, so bounds checks are skipped.
            load_packed_unchecked::<N>(&read, &fixup, walk, line_count, half, qjl)
        } else {
            load_packed_checked::<N>(
                &read,
                &fixup,
                step.origin(comptime!(walk.step_dim)),
                walk,
                line_count,
                half,
                qjl,
                whole_rows,
                checked,
            )
        }
    }

    /// Packed codebook entries are decoded under their stored per-row norms with no extra whole
    /// tensor scale.
    fn per_tensor_scale(&self) -> f32 {
        1.0
    }

    fn read_page_entry(&self, region: &Region) -> PageEntry {
        self.tile.read_page_entry(region)
    }

    /// Binds `entry` to both the primary packed words and the QJL fix-up words, which share the
    /// same page table while norms and residual lengths continue to address their own scales.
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

/// Windows the QJL fix-up tile to `step` when present, or aliases `window` (never read when
/// `!qjl`).
#[cube]
fn resolve_fixup(
    window: &Tile,
    fixup: &ComptimeOption<Tile>,
    step: &Region,
    #[comptime] qjl: bool,
) -> Tile {
    if qjl {
        fixup.clone().unwrap().at(step)
    } else {
        window.clone()
    }
}

/// Unchecked straight-line load of all team lines when `!checked && whole_rows`.
#[cube]
fn load_packed_unchecked<N: Size>(
    read: &Decoded<f32, N>,
    fixup: &Decoded<f32, N>,
    walk: &StepWalk,
    #[comptime] line_count: usize,
    #[comptime] half: usize,
    #[comptime] qjl: bool,
) -> Array<Vector<f32, N>> {
    let (teams, steps_in_flight) = comptime!((walk.team_count, walk.steps_in_flight_count));
    let units_per_step = comptime!(walk.units_per_step_count);
    let per_step = line_count.div_ceil(units_per_step);

    let mut loaded = Array::<Vector<f32, N>>::new(steps_in_flight * per_step);
    #[unroll]
    for c in 0..steps_in_flight {
        let at = c * teams + walk.team;
        #[unroll]
        for p in 0..per_step {
            let line = walk.lane + p * units_per_step;
            loaded[c * per_step + p] = read_packed_line::<N>(read, fixup, at, line, half, qjl);
        }
    }
    loaded
}

/// Checked load of team lines, zeroing lines past `line_count` (and steps past
/// `walk.active_step_count` when `checked`).
#[cube]
fn load_packed_checked<N: Size>(
    read: &Decoded<f32, N>,
    fixup: &Decoded<f32, N>,
    first_step: usize,
    walk: &StepWalk,
    #[comptime] line_count: usize,
    #[comptime] half: usize,
    #[comptime] qjl: bool,
    #[comptime] whole_rows: bool,
    #[comptime] checked: bool,
) -> Array<Vector<f32, N>> {
    let (teams, steps_in_flight) = comptime!((walk.team_count, walk.steps_in_flight_count));
    let units_per_step = comptime!(walk.units_per_step_count);
    let per_step = line_count.div_ceil(units_per_step);

    let mut loaded = Array::<Vector<f32, N>>::new(steps_in_flight * per_step);
    #[unroll]
    for c in 0..steps_in_flight {
        let at = c * teams + walk.team;
        #[unroll]
        for p in 0..per_step {
            loaded[c * per_step + p] = Vector::<f32, N>::cast_from(0u32);
        }
        if !comptime!(checked) || ((first_step + at) as u32) < walk.active_step_count {
            load_packed_step::<N>(
                &mut loaded,
                c * per_step,
                read,
                fixup,
                at,
                walk,
                line_count,
                half,
                qjl,
                whole_rows,
            );
        }
    }
    loaded
}

/// Load every active line of step `at` into `loaded[base..]`.
#[cube]
fn load_packed_step<N: Size>(
    loaded: &mut Array<Vector<f32, N>>,
    #[comptime] base: usize,
    read: &Decoded<f32, N>,
    fixup: &Decoded<f32, N>,
    at: usize,
    walk: &StepWalk,
    #[comptime] line_count: usize,
    #[comptime] half: usize,
    #[comptime] qjl: bool,
    #[comptime] whole_rows: bool,
) {
    let units_per_step = comptime!(walk.units_per_step_count);
    let per_step = line_count.div_ceil(units_per_step);
    #[unroll]
    for p in 0..per_step {
        let line = walk.lane + p * units_per_step;
        if whole_rows || line < line_count {
            loaded[base + p] = read_packed_line::<N>(read, fixup, at, line, half, qjl);
        }
    }
}

/// Read one decoded line for step `at`, dispatching to the QJL fix-up half when `qjl` is enabled.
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

/// Read either the primary codebook line (`line < half`) or its QJL fix-up line (`line >= half`).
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
