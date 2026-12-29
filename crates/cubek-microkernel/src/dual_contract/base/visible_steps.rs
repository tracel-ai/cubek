use super::distance_bias::DistanceBias;
use super::query_lookahead::QueryLookahead;
use crate::dual_contract::{B, G, Q, S};
use core::num::NonZeroUsize;
use cubecl::frontend::OwnedTensor;
use cubecl::tile::procedural::{
    MemoryValues, Procedural, Reads, Recipe, RecipeCoords, RecipeExpand,
};
use cubecl::tile::{Dimension, Partitioning, Region, Space, Tile, Walk};
use cubecl::{self as cubecl, cube, ir::Scope, prelude::*};
use cubek_std::band::{BandAnchor, BandVisibility};

/// Half-open `[start, end)` range of key or query positions.
#[derive(CubeType, Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepSpan {
    pub start: usize,
    pub end: usize,
}

#[cube]
impl StepSpan {
    /// Half-open span `[start, end)`.
    ///
    /// # Guarantees
    ///
    /// Returns a normalized [`StepSpan`]: `[start, end)` when `start < end`, or `0..0` otherwise.
    pub fn new(start: usize, end: usize) -> StepSpan {
        let non_empty = start < end;
        StepSpan {
            start: select(non_empty, start, 0usize),
            end: select(non_empty, end, 0usize),
        }
    }

    /// Empty span containing no positions.
    ///
    /// # Guarantees
    ///
    /// Returns a normalized [`StepSpan`] with `start == 0` and `end == 0`.
    pub fn empty() -> StepSpan {
        StepSpan {
            start: 0usize.runtime(),
            end: 0usize.runtime(),
        }
    }

    /// Whether every position in `[origin, origin + position_count)` lies inside `self`.
    ///
    /// # Assumptions
    ///
    /// `position_count > 0` and `origin + position_count <= usize::MAX`.
    ///
    /// # Guarantees
    ///
    /// Returns `true` iff `self.start <= origin` and `origin + position_count <= self.end`.
    pub fn contains_range(&self, origin: usize, position_count: usize) -> bool {
        // Hot path: assumes `position_count > 0` and `origin + position_count <= usize::MAX`;
        // runtime check omitted to avoid device-side traps on every step.
        self.start <= origin && origin + position_count <= self.end
    }

    /// Intersection of `self` with `[origin, origin + position_count)`, shifted to
    /// `0..position_count`.
    ///
    /// # Guarantees
    ///
    /// Returns a normalized [`StepSpan`] with `end <= position_count`.
    pub fn relative_to(&self, origin: usize, position_count: usize) -> StepSpan {
        let clipped_start = past(self.start, origin).min(position_count);
        let clipped_end = past(self.end, origin).min(position_count);
        StepSpan::new(clipped_start, clipped_end)
    }

    /// Minimal [`StepRange`] of `position_count`-wide steps covering `self`.
    ///
    /// # Assumptions
    ///
    /// `position_count > 0`, `self` is normalized (`start < end` or `start == 0 && end == 0`),
    /// and `self.end + (position_count - 1) <= usize::MAX`.
    ///
    /// # Guarantees
    ///
    /// Returns an empty [`StepRange`] iff `self` is empty; otherwise returns the minimal covering
    /// range with `step_count >= 1`.
    ///
    /// # Panics
    ///
    /// Panics at expansion time if `position_count == 0`.
    pub fn steps_of_position_count(&self, #[comptime] position_count: usize) -> StepRange {
        comptime! {
            assert!(position_count > 0, "position_count must be positive");
        }
        // Hot path: assumes `self` is normalized and `self.end + (position_count - 1) <= usize::MAX`;
        // runtime check omitted to avoid device-side traps on every step.
        let first_step = self.start / position_count;
        let end_step = self.end.div_ceil(position_count);
        StepRange::new(first_step, past(end_step, first_step))
    }
}

/// Contiguous half-open step slice `[first_step, first_step + step_count)` within a walk.
#[derive(CubeType, Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepRange {
    pub first_step: usize,
    pub step_count: usize,
}

#[cube]
impl StepRange {
    /// Step range starting at `first_step` for `step_count` steps.
    ///
    /// # Guarantees
    ///
    /// Returns a normalized [`StepRange`] with `first_step == 0` whenever `step_count == 0`.
    pub fn new(first_step: usize, step_count: usize) -> StepRange {
        StepRange {
            first_step: select(step_count > 0, first_step, 0usize),
            step_count,
        }
    }

    /// Global step range for a virtual box-local slice `(offset, max_step_count)` of `self`.
    ///
    /// # Assumptions
    ///
    /// `self.first_step + self.step_count <= usize::MAX`.
    ///
    /// # Guarantees
    ///
    /// Returns a normalized [`StepRange`] contained in `self`, empty when `offset >= self.step_count`
    /// or `max_step_count == 0`.
    pub fn slice(&self, offset: usize, max_step_count: usize) -> StepRange {
        // Hot path: assumes `self.first_step + self.step_count <= usize::MAX`; runtime check
        // omitted to avoid device-side traps on every box slice.
        let taken = past(self.step_count, offset).min(max_step_count);
        StepRange::new(self.first_step + offset.min(self.step_count), taken)
    }

    /// Interleaved share of `self` for cube `cube_index` out of `turn_count` cubes taking steps in
    /// turns along `S`.
    ///
    /// # Assumptions
    ///
    /// `turn_count > 0`, `cube_index < turn_count`, and
    /// `self.first_step + self.step_count + (turn_count - 1) <= usize::MAX`.
    ///
    /// # Guarantees
    ///
    /// - `1 <= active_cube_count <= turn_count` and `cube_slot < turn_count`.
    /// - Across `cube_index` in `0..turn_count`, `cube_slot` is a bijection onto `0..turn_count`
    ///   and the union of `cube_index + (walk_start + i) * turn_count` for `i` in `0..step_count`
    ///   partitions `[self.first_step, self.first_step + self.step_count)` exactly.
    /// - When `self.step_count > 0`, `step_count > 0` iff `cube_slot < active_cube_count`.
    /// - When `self.step_count == 0`, `active_cube_count == 1`, `cube_slot == cube_index`,
    ///   `walk_start == 0`, and `step_count == 0`.
    ///
    /// # Panics
    ///
    /// Panics at expansion time if `turn_count == 0`.
    pub fn interleaved_turn(
        &self,
        cube_index: usize,
        #[comptime] turn_count: usize,
    ) -> InterleavedStepTurn {
        comptime! {
            assert!(turn_count > 0, "turn_count must be positive");
        }
        // Hot path: assumes `cube_index < turn_count` and
        // `self.first_step + self.step_count + (turn_count - 1) <= usize::MAX`; runtime checks
        // omitted to avoid device-side traps on every cube launch.
        let end_step = self.first_step + self.step_count;
        let i_start = past(self.first_step, cube_index).div_ceil(turn_count);
        let i_end = past(end_step, cube_index).div_ceil(turn_count);
        let step_count = i_end - i_start;
        let walk_start = select(step_count > 0, i_start, 0usize);
        let first_global_step = cube_index + walk_start * turn_count;
        let phase = select(self.step_count > 0, self.first_step % turn_count, 0usize);
        let cube_slot = (cube_index + (turn_count - phase)) % turn_count;
        let active_cube_count = self.step_count.min(turn_count).max(1usize);

        InterleavedStepTurn {
            walk_start,
            first_global_step,
            step_count,
            cube_slot,
            active_cube_count,
        }
    }
}

/// One interleaved cube's local walk slice and dense merge slot over a box's global [`StepRange`].
#[derive(CubeType, Clone, Copy, Debug, PartialEq, Eq)]
pub struct InterleavedStepTurn {
    /// First local step index in the cube's interleaved walk.
    pub walk_start: usize,
    /// Global key step index corresponding to `walk_start`.
    pub first_global_step: usize,
    /// Number of local steps this cube walks.
    pub step_count: usize,
    /// Remapped dense slot index in `0..turn_count`; active cubes occupy `0..active_cube_count`.
    pub cube_slot: usize,
    /// Number of active cubes participating in the box's merge (`1..=turn_count`).
    pub active_cube_count: usize,
}

/// Partition of a cube's local steps into leading masked, interior unmasked, and trailing masked
/// segments.
#[derive(CubeType, Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepSplit {
    pub leading_masked_count: usize,
    pub unmasked_count: usize,
    pub trailing_masked_count: usize,
}

#[cube]
impl StepSplit {
    /// Total masked boundary steps (leading plus trailing).
    ///
    /// # Assumptions
    ///
    /// `self.leading_masked_count + self.trailing_masked_count <= usize::MAX`.
    ///
    /// # Guarantees
    ///
    /// Returns `self.leading_masked_count + self.trailing_masked_count`.
    pub fn masked_count(&self) -> usize {
        // Hot path: assumes `self.leading_masked_count + self.trailing_masked_count <= usize::MAX`;
        // runtime check omitted to avoid device-side traps on every walk.
        self.leading_masked_count + self.trailing_masked_count
    }
}

/// Which keys a query sees, and the bias its scores are summed with: at a key it sees, zero or,
/// under a [distance bias](VisibleSteps::with_distance_bias), the table's; the minimum value
/// elsewhere. A microkernel that holds a tile of scores sums the bias into it; one that scores keys
/// in its own registers asks [`sees`](VisibleSteps::sees) and [`seen_bias`](VisibleSteps::seen_bias).
/// A query sees the first `attended` keys; under [`Causal`](BandVisibility::Causal) none past
/// its own position: query `q` of `queries` sees key `s` where `s + queries ≤ q + queries_end`;
/// under [`Windowed`](BandVisibility::Window) none `window` or more before it either, where
/// `s + queries + window > q + queries_end`; under [`Recent`](BandVisibility::Trailing) the last
/// `window` of them, where `s + window ≥ attended`; and, where there is a mask, none whose cell is
/// not zero. Under a [lookahead](VisibleSteps::with_lookahead) a query sees that many keys past
/// its own position besides.
///
/// A distance is counted back from the query's position: `q + queries_end − queries` under a causal
/// visibility, the last attended key's under any other.
#[derive(CubeType, Clone)]
pub struct VisibleSteps {
    /// Keys attended, a prefix of the buffers': none past it is read.
    attended: u32,
    seq_q: u32,
    /// The key position just past the last query: the attended keys' end where the queries are
    /// their last positions, `seq_q` where they are the first.
    queries_end: u32,
    /// The mask cut to the owner's sequence and key head: a key whose cell is not zero is hidden.
    mask: ComptimeOption<MemoryValues>,
    /// The box [`new`](Self::new) was asked about, which a table of scores is cut to.
    owner: ComptimeOption<Region>,
    /// Where the sequence's queries start among those lying end to end, zero otherwise.
    first_query: u32,
    distance_bias: ComptimeOption<DistanceBias>,
    lookahead: ComptimeOption<QueryLookahead>,
    #[cube(comptime)]
    visibility: BandVisibility,
}

#[cube]
impl VisibleSteps {
    /// Keys attended, a prefix of the buffers' keys: none past it is read.
    pub fn attended(&self) -> u32 {
        self.attended
    }

    /// Queries of the owner's sequence.
    pub fn seq_q(&self) -> u32 {
        self.seq_q
    }

    /// First row of the owner's sequence when queries lie end to end; zero for dense queries.
    pub fn first_query(&self) -> u32 {
        self.first_query
    }

    /// What the queries of `owner`'s sequence and key head see: its sequence's attended length
    /// ([`attended_length`](VisibleSteps::attended_length)); `queries` of them, or, where every
    /// sequence's queries lie end to end, the count of its run of `query_ends`, their cumulative
    /// counts, over `queries` in all; and the cells of `mask`, over `[B, KV, G, Q, S]`, where there
    /// is one.
    ///
    /// # Assumptions
    ///
    /// `len` holds at least one entry, and so does `query_ends` where it is given: a launch of no
    /// sequence runs no cube.
    ///
    /// # Guarantees
    ///
    /// Where the ends never decrease and the last is `queries`, a run holds the queries its ends
    /// count. Whatever `len` and `query_ends` hold, no key at or past `keys` is seen, and a run
    /// holds no query past the `queries` there are: an end is read as at most `queries`, and a
    /// start as at most its end. An owner past the entries of `query_ends` reads the last.
    #[allow(
        clippy::clone_on_copy,
        reason = "the cube macro expands no dereference of a comptime option, only its clone"
    )]
    pub fn new(
        len: &Tensor<u32>,
        query_ends: &ComptimeOption<&Tensor<u32>>,
        owner: &Region,
        queries: u32,
        keys: u32,
        mask: &ComptimeOption<Tile>,
        #[comptime] visibility: BandVisibility,
    ) -> VisibleSteps {
        let sequence = owner.origin(B);
        let attended = VisibleSteps::attended_length(len, sequence, keys);
        let (first_query, queries) = query_ends
            .clone()
            .map::<(u32, u32), _>(|ends| {
                let (start, end) = VisibleSteps::run_bounds(ends, sequence, queries);
                (start, end - start)
            })
            .unwrap_or((0u32, queries));
        // A box that starts past its sequence's run holds no query, so it attends no key.
        let attended = query_ends
            .clone()
            .map::<u32, _>(|_| select(u32::cast_from(owner.origin(Q)) < queries, attended, 0u32))
            .unwrap_or(attended);
        let queries_end = match visibility.anchor() {
            Some(BandAnchor::First) => queries,
            Some(BandAnchor::Last) | None => attended,
        };

        VisibleSteps {
            attended,
            seq_q: queries,
            queries_end,
            mask: mask.clone().map(|mask| mask.at(owner).values()),
            owner: ComptimeOption::new_Some(owner.clone()),
            first_query,
            distance_bias: ComptimeOption::new_None(),
            lookahead: ComptimeOption::new_None(),
            visibility,
        }
    }

    /// The same keys, each seen score summed with the cell of `table`, `[B, KV, G, Q, S]` with the
    /// distance along `S`, at the key's distance before its query, where there is a table.
    ///
    /// # Assumptions
    ///
    /// - `self` comes from [`new`](VisibleSteps::new), which states the box `table` is cut to.
    /// - `table` holds a row for each query, the sequences' rows end to end where
    ///   [`new`](VisibleSteps::new) was given their ends.
    ///
    /// # Guarantees
    ///
    /// A distance at or past the table's extent along `S` adds zero.
    ///
    /// # Panics
    ///
    /// Panics at expansion time for a table over keys stated by
    /// [`of_keys`](VisibleSteps::of_keys).
    #[allow(
        clippy::clone_on_copy,
        reason = "the cube macro expands no dereference of a comptime option, only its clone"
    )]
    pub fn with_distance_bias(&self, table: &ComptimeOption<Tile>) -> VisibleSteps {
        let distance_bias = table.clone().map(|table| {
            let owner = self.owner.clone().unwrap();
            DistanceBias::new(&table, &owner, self.first_query)
        });

        VisibleSteps {
            attended: self.attended,
            seq_q: self.seq_q,
            queries_end: self.queries_end,
            mask: self.mask.clone(),
            owner: self.owner.clone(),
            first_query: self.first_query,
            distance_bias,
            lookahead: self.lookahead.clone(),
            visibility: comptime!(self.visibility),
        }
    }

    /// The same queries, each also seeing as many keys past its own position as its entry of
    /// `counts` says, where there are counts: `[b, q]`, or `[1, Σ q_b]` for queries lying end to
    /// end.
    ///
    /// # Assumptions
    ///
    /// - `self` comes from [`new`](VisibleSteps::new), under a causal visibility.
    /// - `counts` holds `u32` and at least one entry.
    ///
    /// # Guarantees
    ///
    /// A count only widens, the window still opening at the query's position.
    ///
    /// # Panics
    ///
    /// Panics at expansion time for counts over keys stated by
    /// [`of_keys`](VisibleSteps::of_keys).
    #[allow(
        clippy::clone_on_copy,
        reason = "the cube macro expands no dereference of a comptime option, only its clone"
    )]
    pub fn with_lookahead(&self, counts: &ComptimeOption<OwnedTensor<u32>>) -> VisibleSteps {
        let lookahead = counts.clone().map(|counts| {
            let owner = self.owner.clone().unwrap();
            QueryLookahead {
                counts,
                sequence: owner.origin(B),
                first_query: self.first_query,
            }
        });

        VisibleSteps {
            attended: self.attended,
            seq_q: self.seq_q,
            queries_end: self.queries_end,
            mask: self.mask.clone(),
            owner: self.owner.clone(),
            first_query: self.first_query,
            distance_bias: self.distance_bias.clone(),
            lookahead,
            visibility: comptime!(self.visibility),
        }
    }

    /// The keys sequence `sequence` attends: its entry of `len`, read by stride, so a single
    /// length bound at stride zero is every sequence's.
    ///
    /// # Assumptions
    ///
    /// `len` holds at least one entry: a launch of no sequence runs no cube.
    ///
    /// # Guarantees
    ///
    /// At most `keys`: a length past them attends as a length of the keys there are. A sequence
    /// past the entries of `len` reads the last.
    pub fn attended_length(len: &Tensor<u32>, sequence: usize, keys: u32) -> u32 {
        let entry = VisibleSteps::capped_entry(sequence, len.shape(0));
        len[entry * len.stride(0)].min(keys)
    }

    /// What `queries` see of the first `keys` keys, with no mask: a launch that states the keys
    /// as one count for every sequence, as the backward walks do.
    pub fn of_keys(
        keys: u32,
        queries: u32,
        #[comptime] visibility: BandVisibility,
    ) -> VisibleSteps {
        let queries_end = match visibility.anchor() {
            Some(BandAnchor::First) => queries,
            Some(BandAnchor::Last) | None => keys,
        };

        VisibleSteps {
            attended: keys,
            seq_q: queries,
            queries_end,
            mask: ComptimeOption::new_None(),
            owner: ComptimeOption::new_None(),
            first_query: 0u32,
            distance_bias: ComptimeOption::new_None(),
            lookahead: ComptimeOption::new_None(),
            visibility,
        }
    }

    /// The bias the scores are summed with, over `partitioning`'s heads, queries and keys.
    pub fn bias<E: Numeric>(&self, partitioning: &Partitioning) -> Tile {
        self.bias_over::<E>(
            partitioning,
            comptime!(partitioning.space().subspace(&[G, Q, S])),
        )
    }

    /// The bias over `partitioning`'s heads, keys and queries, the keys before the queries: as a
    /// walk owned by the keys holds its scores.
    pub fn keys_first_bias<E: Numeric>(&self, partitioning: &Partitioning) -> Tile {
        self.bias_over::<E>(
            partitioning,
            comptime!(partitioning.space().subspace(&[G, S, Q])),
        )
    }

    /// Whether a step of `step_key_count` keys can lie wholly inside the unmasked interior.
    ///
    /// # Assumptions
    ///
    /// `step_key_count > 0`.
    ///
    /// # Guarantees
    ///
    /// Returns `true` iff `self.mask.is_none()` and any sliding window on `self.visibility` has
    /// length at least `step_key_count`.
    ///
    /// # Panics
    ///
    /// Panics at expansion time if `step_key_count == 0`.
    pub fn has_unmasked_step_of_key_count(
        &self,
        #[comptime] step_key_count: usize,
    ) -> comptime_type!(bool) {
        comptime!(can_have_unmasked_step(
            self.mask.is_some(),
            self.visibility,
            step_key_count,
        ))
    }

    /// Smallest [`StepSpan`] covering every key visible to at least one in-bounds query among the
    /// first `region_query_count` queries of `region`.
    ///
    /// # Assumptions
    ///
    /// `region` spans `Q`, `region_query_count > 0`, and
    /// `region.origin(Q) + region_query_count + self.queries_end as usize + self.attended as usize
    /// <= usize::MAX`.
    ///
    /// # Guarantees
    ///
    /// Returns a normalized [`StepSpan`] with `end <= self.attended`; every key `k` where
    /// `self.sees(head, q, k)` holds for some in-bounds query `q` of `region` satisfies
    /// `start <= k < end`.
    ///
    /// # Panics
    ///
    /// Panics at expansion time if `region` does not span `Q` or `region_query_count == 0`.
    pub fn visible_keys(&self, region: &Region, #[comptime] region_query_count: usize) -> StepSpan {
        comptime! {
            assert!(region_query_count > 0, "region_query_count must be positive");
        }
        visible_key_span(
            self.attended as usize,
            self.seq_q as usize,
            self.queries_end as usize,
            region.origin(Q),
            &self.lookahead,
            region_query_count,
            self.visibility,
        )
    }

    /// Largest [`StepSpan`] whose every key is visible to every in-bounds query among the first
    /// `region_query_count` queries of `region` with no explicit mask.
    ///
    /// # Assumptions
    ///
    /// `region` spans `Q`, `region_query_count > 0`, and
    /// `region.origin(Q) + region_query_count + self.queries_end as usize + self.attended as usize
    /// <= usize::MAX`.
    ///
    /// # Guarantees
    ///
    /// Returns [`StepSpan::empty`] when `self.mask.is_some()` or `region` starts at or past
    /// `self.seq_q`; otherwise returns a normalized [`StepSpan`] with `end <= self.attended` such
    /// that every key in `[start, end)` is seen by every in-bounds query of `region` on every
    /// head.
    ///
    /// # Panics
    ///
    /// Panics at expansion time if `region` does not span `Q` or `region_query_count == 0`.
    pub fn seen_by_all(&self, region: &Region, #[comptime] region_query_count: usize) -> StepSpan {
        comptime! {
            assert!(region_query_count > 0, "region_query_count must be positive");
        }
        seen_by_all_key_span(
            self.attended as usize,
            self.seq_q as usize,
            self.queries_end as usize,
            region.origin(Q),
            &self.lookahead,
            region_query_count,
            self.visibility,
            comptime!(self.mask.is_some()),
        )
    }

    /// Minimal [`StepRange`] of `keys_per_step`-wide key steps visible to at least one in-bounds
    /// query among the first `region_query_count` queries of `region`.
    ///
    /// # Assumptions
    ///
    /// `region` spans `Q`, `region_query_count > 0`, `keys_per_step > 0`,
    /// `region.origin(Q) + region_query_count + self.queries_end as usize + self.attended as usize
    /// <= usize::MAX`, and
    /// `self.attended as usize + (keys_per_step - 1) <= usize::MAX`.
    ///
    /// # Guarantees
    ///
    /// Returns a normalized [`StepRange`] with
    /// `first_step + step_count <= self.attended.div_ceil(keys_per_step)` covering every key in
    /// [`visible_keys`](Self::visible_keys).
    ///
    /// # Panics
    ///
    /// Panics at expansion time if `region` does not span `Q`, `region_query_count == 0`, or
    /// `keys_per_step == 0`.
    pub fn key_steps(
        &self,
        region: &Region,
        #[comptime] region_query_count: usize,
        #[comptime] keys_per_step: usize,
    ) -> StepRange {
        self.visible_keys(region, region_query_count)
            .steps_of_position_count(keys_per_step)
    }

    /// Interleaved key-step share of `region` for the cube owning `run` out of `turn_count` cubes
    /// taking steps in turns along `S`.
    ///
    /// # Assumptions
    ///
    /// `region` spans `Q`, `run` spans `S` with `run.position(S) < turn_count`,
    /// `region_query_count > 0`, `keys_per_step > 0`, `turn_count > 0`,
    /// `region.origin(Q) + region_query_count + self.queries_end as usize + self.attended as usize
    /// <= usize::MAX`,
    /// `self.attended as usize + (keys_per_step - 1) <= usize::MAX`, and
    /// `(self.attended as usize).div_ceil(keys_per_step) + (turn_count - 1) <= usize::MAX`.
    ///
    /// # Guarantees
    ///
    /// Returns the interleaved share of `self.key_steps(region, region_query_count, keys_per_step)`
    /// for cube `run.position(S)` among `turn_count` turns.
    ///
    /// # Panics
    ///
    /// Panics at expansion time if `region` does not span `Q`, `run` does not span `S`,
    /// `region_query_count == 0`, `keys_per_step == 0`, or `turn_count == 0`.
    pub fn interleaved_key_turn(
        &self,
        region: &Region,
        run: &Walk,
        #[comptime] region_query_count: usize,
        #[comptime] keys_per_step: usize,
        #[comptime] turn_count: usize,
    ) -> InterleavedStepTurn {
        self.key_steps(region, region_query_count, keys_per_step)
            .interleaved_turn(run.position(S), turn_count)
    }

    /// Minimal [`StepRange`] of `queries_per_step`-wide query steps containing every in-bounds
    /// query that sees at least one attended key among the first `region_key_count` keys of
    /// `region`.
    ///
    /// # Assumptions
    ///
    /// `region` spans `S`, `region_key_count > 0`, `queries_per_step > 0`,
    /// `region.origin(S).max(self.attended as usize) + self.seq_q as usize + self.queries_end as usize <= usize::MAX`,
    /// and `self.seq_q as usize + (queries_per_step - 1) <= usize::MAX`.
    ///
    /// # Guarantees
    ///
    /// Returns a normalized [`StepRange`] with
    /// `first_step + step_count <= self.seq_q.div_ceil(queries_per_step)`, taking no lookahead
    /// into account.
    ///
    /// # Panics
    ///
    /// Panics at expansion time if `region` does not span `S`, `region_key_count == 0`, or
    /// `queries_per_step == 0`.
    pub fn query_steps(
        &self,
        region: &Region,
        #[comptime] region_key_count: usize,
        #[comptime] queries_per_step: usize,
    ) -> StepRange {
        comptime! {
            assert!(region_key_count > 0, "region_key_count must be positive");
        }
        visible_query_span(
            self.attended as usize,
            self.seq_q as usize,
            self.queries_end as usize,
            region.origin(S),
            region_key_count,
            self.visibility,
        )
        .steps_of_position_count(queries_per_step)
    }

    /// Tight upper bound on [`key_steps`](Self::key_steps)`.step_count` for any query box of
    /// `region_query_count` queries over a sequence attending `attended` keys under `visibility`.
    ///
    /// # Assumptions
    ///
    /// `attended <= u32::MAX as usize`, `region_query_count > 0`, `keys_per_step > 0`, and
    /// `attended + (keys_per_step - 1) <= usize::MAX`. Where the boxes walked have a
    /// [lookahead](VisibleSteps::with_lookahead), `visibility` is [`BandVisibility::All`].
    ///
    /// # Guarantees
    ///
    /// For every query box of `region_query_count` queries on a sequence with `attended` keys,
    /// `visible.key_steps(region, region_query_count, keys_per_step).step_count <= result`.
    ///
    /// # Panics
    ///
    /// Panics at expansion time if `region_query_count == 0` or `keys_per_step == 0`.
    pub fn max_key_steps(
        attended: usize,
        #[comptime] region_query_count: usize,
        #[comptime] keys_per_step: usize,
        #[comptime] visibility: BandVisibility,
    ) -> usize {
        comptime! {
            assert!(region_query_count > 0, "region_query_count must be positive");
            assert!(keys_per_step > 0, "keys_per_step must be positive");
        }
        max_visible_key_steps(attended, region_query_count, keys_per_step, visibility)
    }

    /// The biases a walk over `region`'s keys sums its steps' scores with, over `partitioning`'s
    /// heads, queries and keys ([`StepBias`]): none on a step whose every key every in-bounds
    /// query of `region` sees, the visibility's on any other.
    ///
    /// # Assumptions
    ///
    /// `partitioning` spans `[G, Q, S]`, `region` spans `Q`, `region_query_count > 0`,
    /// `step_key_count > 0`, and
    /// `region.origin(Q) + region_query_count + self.queries_end as usize + self.attended as usize
    /// <= usize::MAX`.
    ///
    /// # Guarantees
    ///
    /// Sets `unmasked` to `Some` iff `has_unmasked_step_of_key_count(step_key_count)` is true and
    /// there is no distance bias, sets `seen_by_all` to [`StepSpan::empty`] whenever `unmasked` is
    /// `None`, and sets `has_leading_mask` to `self.visibility.window_count().is_some()`.
    ///
    /// # Panics
    ///
    /// Panics at expansion time if `partitioning` does not span `[G, Q, S]`,
    /// `region_query_count == 0`, `step_key_count == 0`, or (when
    /// `has_unmasked_step_of_key_count(step_key_count)` is true) `region` does not span `Q`.
    pub fn step_bias<E: Numeric>(
        &self,
        partitioning: &Partitioning,
        region: &Region,
        #[comptime] region_query_count: usize,
        #[comptime] step_key_count: usize,
    ) -> StepBias {
        comptime! {
            assert!(region_query_count > 0, "region_query_count must be positive");
        }
        let has_unmasked = self.has_unmasked_step_of_key_count(step_key_count);
        // A distance bias hides no key, and still leaves no step unbiased.
        let has_unmasked = comptime!(has_unmasked && self.distance_bias.is_none());
        let seen_by_all = if has_unmasked {
            self.seen_by_all(region, region_query_count)
        } else {
            StepSpan::empty()
        };
        StepBias {
            masked: self.bias::<E>(partitioning),
            unmasked: self.unmasked_bias::<E>(partitioning, has_unmasked),
            seen_by_all,
            has_leading_mask: comptime!(self.visibility.window_count().is_some()),
        }
    }

    /// Whether query `query` of head `head` in its key head's group sees key `key`.
    ///
    /// # Assumptions
    ///
    /// Under a causal visibility, `key + self.seq_q <= u32::MAX` and
    /// `query + self.queries_end + self.attended <= u32::MAX`. When `self.mask` is `Some`, `(head, query, key)`
    /// lies in bounds of the mask's `[G, Q, S]` coordinates.
    ///
    /// # Guarantees
    ///
    /// Returns `true` iff `key < self.attended`, `query` sees `key` under `self.visibility`, and
    /// any explicit mask cell at `(head, query, key)` is zero.
    pub fn sees(&self, head: u32, query: u32, key: u32) -> bool {
        // Hot path: assumes causal position sums fit in `u32` and mask coordinates are in bounds;
        // runtime checks omitted on every score cell.
        key < self.attended && self.placed_sees(query, key) && self.mask_shows(head, query, key)
    }

    /// What the score of query `query` of head `head` over key `key` is summed with where the query
    /// sees the key: the distance bias's cell at their distance, a key past the query counting as
    /// distance zero, and zero where there is no distance bias. A key the query does not see has a
    /// value all the same, which the caller leaves unused.
    #[allow(
        clippy::clone_on_copy,
        reason = "the cube macro expands no dereference of a comptime option, only its clone"
    )]
    pub fn seen_bias<E: Numeric>(&self, head: u32, query: u32, key: u32) -> E {
        self.distance_bias
            .clone()
            .map::<E, _>(|bias| bias.at::<E>(head, query, self.distance_back(query, key)))
            .unwrap_or(E::from_int(0))
    }
}

#[cube]
impl VisibleSteps {
    /// Whether a distance bias weighs the seen keys.
    pub(crate) fn is_distance_biased(&self) -> comptime_type!(bool) {
        comptime!(self.distance_bias.is_some())
    }

    /// Zero bias tile for unmasked steps when `has_unmasked`, else none.
    ///
    /// Assumes `partitioning` spans `[G, Q, S]` when `has_unmasked` is true.
    fn unmasked_bias<E: Numeric>(
        &self,
        partitioning: &Partitioning,
        #[comptime] has_unmasked: bool,
    ) -> ComptimeOption<Tile> {
        if has_unmasked {
            ComptimeOption::new_Some(
                Procedural::zero::<E>(comptime!(partitioning.space().subspace(&[G, Q, S])))
                    .tile_in::<E>(partitioning),
            )
        } else {
            ComptimeOption::new_None()
        }
    }

    /// Where sequence `sequence`'s run of `ends`, the cumulative counts of `queries` lying end to
    /// end, starts and ends: the end at most `queries`, the start at most the end.
    fn run_bounds(ends: &Tensor<u32>, sequence: usize, queries: u32) -> (u32, u32) {
        let run = VisibleSteps::capped_entry(sequence, ends.shape(0));
        let stride = ends.stride(0);
        let end = ends[run * stride].min(queries);
        let mut start = 0u32;
        if run > 0 {
            start = ends[(run - 1) * stride].min(end);
        }
        (start, end)
    }

    /// How many positions key `key` lies before query `query`, zero for a key past it.
    fn distance_back(&self, query: u32, key: u32) -> u32 {
        let (query, key) = (query as usize, key as usize);
        let queries_end = self.queries_end as usize;
        let distance = if comptime!(self.visibility.is_causal()) {
            past(query + queries_end, key + self.seq_q as usize)
        } else {
            past(queries_end, key + 1)
        };
        distance as u32
    }

    /// `sequence`, a sequence's entry of a tensor holding `entries`, read as the last past them.
    ///
    /// Assumes `entries > 0`.
    fn capped_entry(sequence: usize, entries: usize) -> usize {
        sequence.min(entries - 1)
    }

    /// Whether query `query` sees key `key` by their positions: under a causal visibility none
    /// past its own and its lookahead, and under a window none before it.
    ///
    /// Assumes under a causal visibility that `key + self.seq_q <= u32::MAX` and
    /// `query + self.queries_end + self.attended <= u32::MAX`.
    fn placed_sees(&self, query: u32, key: u32) -> bool {
        if comptime!(self.visibility.is_causal()) {
            self.within_window(query, key) && key + self.seq_q <= self.causal_reach(query)
        } else {
            self.within_window(query, key)
        }
    }

    /// The position sum query `query` sees keys up to under a causal visibility.
    fn causal_reach(&self, query: u32) -> u32 {
        let reach = query + self.queries_end;
        looked_ahead(&self.lookahead, reach, query, self.attended)
    }

    /// Whether key `key` lies in query `query`'s window, where the visibility has one: under a
    /// causal visibility fewer than `window` before the query, otherwise among the last `window`
    /// attended.
    ///
    /// Assumes under [`BandVisibility::Window`] that `key + self.seq_q <= u32::MAX` and
    /// `query + self.queries_end <= u32::MAX`.
    fn within_window(&self, query: u32, key: u32) -> bool {
        match comptime!(window_kind(self.visibility)) {
            WindowKind::Unbounded => true.runtime(),
            WindowKind::Causal(window) => {
                past_u32(query + self.queries_end, key + self.seq_q) < comptime!(window as u32)
            }
            WindowKind::Recent(window) => past_u32(self.attended, key) <= comptime!(window as u32),
        }
    }

    /// Whether the mask, where there is one, leaves key `key` seen by query `query` of head `head`.
    ///
    /// Assumes `(head, query, key)` lies in bounds of `self.mask` when present.
    #[allow(
        clippy::clone_on_copy,
        reason = "the cube macro expands no dereference of a comptime option, only its clone"
    )]
    fn mask_shows(&self, head: u32, query: u32, key: u32) -> bool {
        self.mask
            .clone()
            .map::<bool, _>(|mask| VisibleSteps::cell_is_zero(&mask, head, query, key))
            .unwrap_or(true)
    }

    /// Whether `mask`'s cell of head `head`, query `query` and key `key` is zero.
    ///
    /// Assumes `(head, query, key)` lies in bounds of `mask`'s `[G, Q, S]` dimensions.
    fn cell_is_zero(mask: &MemoryValues, head: u32, query: u32, key: u32) -> bool {
        let mut cell = Sequence::<u32>::new();
        cell.push(head);
        cell.push(query);
        cell.push(key);
        mask.read::<u32>(comptime!(vec![G, Q, S]), &cell) == 0
    }

    /// The bias over `space`, laid out as the scores it is summed into.
    ///
    /// Assumes `space` is a subspace of `partitioning.space()`.
    fn bias_over<E: Numeric>(&self, partitioning: &Partitioning, #[comptime] space: Space) -> Tile {
        Procedural::new::<E, VisibleSteps>(
            space,
            VisibleSteps {
                attended: self.attended,
                seq_q: self.seq_q,
                queries_end: self.queries_end,
                mask: self.mask.clone(),
                owner: self.owner.clone(),
                first_query: self.first_query,
                distance_bias: self.distance_bias.clone(),
                lookahead: self.lookahead.clone(),
                visibility: comptime!(self.visibility),
            },
        )
        .tile_in::<E>(partitioning)
    }
}

#[cube]
impl<E: Numeric> Recipe<E> for VisibleSteps {
    fn evaluate(&self, coordinates: &RecipeCoords) -> E {
        let (head, query, key) = (
            coordinates.along(G),
            coordinates.along(Q),
            coordinates.along(S),
        );
        let seen = self.sees(head, query, key);

        select(seen, self.seen_bias::<E>(head, query, key), E::min_value())
    }
}

impl Reads for VisibleStepsExpand {
    fn reads(&self, _scope: &Scope, dimension: Dimension) -> bool {
        let cells = self.mask.is_some() || self.distance_bias.is_some();
        dimension == S
            || ((self.visibility.is_causal() || cells) && dimension == Q)
            || (cells && dimension == G)
    }
}

/// The biases of a walk's steps ([`VisibleSteps::step_bias`]): a step that lies within
/// `seen_by_all`, which every in-bounds query of the walk's region sees, sums its scores with
/// `unmasked`, zero everywhere, which the softmax takes as no bias ([`Procedural::zero`]): the max
/// over the raw scores, scaled once a row, and each cell's exponential one multiply-add. Any other
/// step sums with `masked`, the visibility's, read at each cell. Under a sliding window, a walk's
/// steps split into leading masked, interior unmasked, and trailing masked segments
/// ([`split_steps`](Self::split_steps)).
///
/// # Assumptions
///
/// `masked`, and `unmasked` when present, span `[G, Q, S]`. `seen_by_all` is normalized,
/// `has_leading_mask` is `true` whenever `seen_by_all.start > 0`, and `seen_by_all` is empty
/// (`0..0`) whenever `unmasked` is `None`.
#[derive(CubeType, Clone)]
pub struct StepBias {
    pub masked: Tile,
    /// Zero bias for steps every in-bounds query of the walk's region sees whole; absent when a
    /// mask or a distance bias is present, or a window is narrower than one step.
    pub unmasked: ComptimeOption<Tile>,
    /// Key span seen by every in-bounds query of the walk's region with no mask.
    pub seen_by_all: StepSpan,
    /// Whether the visibility carries a sliding window that can hide leading keys.
    #[cube(comptime)]
    pub has_leading_mask: bool,
}

#[cube]
impl StepBias {
    /// Both biases windowed to `region`.
    ///
    /// # Assumptions
    ///
    /// `region`'s path covers the placement depth of `self.masked` (and `self.unmasked` when
    /// present).
    ///
    /// # Guarantees
    ///
    /// Preserves `seen_by_all`, `has_leading_mask`, and the presence of `unmasked`.
    ///
    /// # Panics
    ///
    /// Panics at expansion time if `region`'s path does not cover the bias tiles' placement depth.
    pub fn at(&self, region: &Region) -> StepBias {
        StepBias {
            masked: self.masked.at(region),
            unmasked: StepBias::window_unmasked(&self.unmasked, region),
            seen_by_all: StepSpan {
                start: self.seen_by_all.start,
                end: self.seen_by_all.end,
            },
            has_leading_mask: comptime!(self.has_leading_mask),
        }
    }

    /// Partition of `step_count` local steps starting at global step `first_global_step` (stepping
    /// by `turn_count` global steps of `region_key_count` keys each) into leading masked, interior
    /// unmasked, and trailing masked segments.
    ///
    /// # Assumptions
    ///
    /// `region_key_count > 0`, `turn_count > 0`,
    /// `self.seen_by_all.end + (region_key_count - 1) <= usize::MAX`, and
    /// `self.seen_by_all.end.div_ceil(region_key_count) + (turn_count - 1) <= usize::MAX`.
    ///
    /// # Guarantees
    ///
    /// - `leading_masked_count + unmasked_count + trailing_masked_count == step_count`.
    /// - When `self.unmasked` is `None`, returns `leading_masked_count == 0`,
    ///   `unmasked_count == 0`, and `trailing_masked_count == step_count`.
    /// - Every local step `k` in `leading_masked_count..leading_masked_count + unmasked_count`
    ///   corresponds to global step `g = first_global_step + k * turn_count` whose key range
    ///   `[g * region_key_count, (g + 1) * region_key_count)` lies inside `self.seen_by_all`.
    ///
    /// # Panics
    ///
    /// Panics at expansion time if `region_key_count == 0` or `turn_count == 0`.
    pub fn split_steps(
        &self,
        first_global_step: usize,
        step_count: usize,
        #[comptime] region_key_count: usize,
        #[comptime] turn_count: usize,
    ) -> StepSplit {
        comptime! {
            assert!(region_key_count > 0, "region_key_count must be positive");
            assert!(turn_count > 0, "turn_count must be positive");
        }
        // Hot path: assumes `self.seen_by_all` is normalized,
        // `self.seen_by_all.end + (region_key_count - 1) <= usize::MAX`,
        // `self.seen_by_all.end.div_ceil(region_key_count) + (turn_count - 1) <= usize::MAX`,
        // `self.has_leading_mask` holds whenever `self.seen_by_all.start > 0`, and
        // `self.seen_by_all` is empty when `self.unmasked` is `None`; runtime checks omitted to
        // avoid device-side traps on every walk.
        step_split_compute(
            &self.seen_by_all,
            first_global_step,
            step_count,
            region_key_count,
            turn_count,
            self.has_leading_mask,
        )
    }
}

#[cube]
impl StepBias {
    /// Window `unmasked` to `region` when present.
    ///
    /// Assumes `region`'s path covers the placement depth of `unmasked` when `Some`.
    fn window_unmasked(unmasked: &ComptimeOption<Tile>, region: &Region) -> ComptimeOption<Tile> {
        #[comptime]
        match unmasked {
            ComptimeOption::Some(unmasked) => ComptimeOption::new_Some(unmasked.at(region)),
            ComptimeOption::None => ComptimeOption::new_None(),
        }
    }
}

/// Window shape extracted from [`BandVisibility`] with any window length capped at `u32::MAX`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WindowKind {
    Unbounded,
    Causal(usize),
    Recent(usize),
}

/// Window length capped at `u32::MAX` so device `u32` arithmetic and 32-bit address conversions
/// never truncate a large window.
fn capped_window(window: NonZeroUsize) -> usize {
    window.get().min(u32::MAX as usize)
}

/// Window shape and `u32`-capped length of `visibility`.
fn window_kind(visibility: BandVisibility) -> WindowKind {
    match visibility {
        BandVisibility::All | BandVisibility::Causal { .. } => WindowKind::Unbounded,
        BandVisibility::Window {
            window_count: window,
            ..
        } => WindowKind::Causal(capped_window(window)),
        BandVisibility::Trailing {
            window_count: window,
        } => WindowKind::Recent(capped_window(window)),
    }
}

/// Whether a step of `step_key_count` keys can lie wholly inside the unmasked interior under
/// `(has_mask, visibility)`.
///
/// Assumes `step_key_count > 0` (panics otherwise).
fn can_have_unmasked_step(
    has_mask: bool,
    visibility: BandVisibility,
    step_key_count: usize,
) -> bool {
    assert!(step_key_count > 0, "step_key_count must be positive");
    !has_mask
        && visibility
            .window_count()
            .is_none_or(|window| window.get() >= step_key_count)
}

/// How far `value` lies past `start`: none where it does not.
#[cube]
fn past(value: usize, start: usize) -> usize {
    value.max(start) - start
}

/// How far `value` lies past `start` in `u32`: none where it does not.
#[cube]
fn past_u32(value: u32, start: u32) -> u32 {
    value.max(start) - start
}

/// `reach`, extended by query `query`'s lookahead where there is one.
#[cube]
fn looked_ahead(
    lookahead: &ComptimeOption<QueryLookahead>,
    reach: u32,
    query: u32,
    attended: u32,
) -> u32 {
    #[comptime]
    match lookahead {
        ComptimeOption::Some(lookahead) => reach + lookahead.at(query, attended),
        ComptimeOption::None => reach,
    }
}

/// `reach`, or under a lookahead the widest reach of the box's queries, the narrowest with
/// `intersect`.
#[cube]
fn box_end_reach(
    lookahead: &ComptimeOption<QueryLookahead>,
    reach: usize,
    q_origin: usize,
    query_count: usize,
    queries_end: usize,
    attended: usize,
    #[comptime] intersect: bool,
) -> usize {
    #[comptime]
    match lookahead {
        ComptimeOption::Some(lookahead) => {
            lookahead.box_reach(q_origin, query_count, queries_end, attended, intersect)
        }
        ComptimeOption::None => reach,
    }
}

/// Upper key limit (exclusive) visible to a query with reach `reach`.
#[cube]
fn seen_below_limit(
    attended: usize,
    seq_q: usize,
    reach: usize,
    #[comptime] visibility: BandVisibility,
) -> usize {
    if visibility.is_causal() {
        attended.min(past(reach, seq_q))
    } else {
        attended
    }
}

/// Lower key limit (inclusive) visible to a query with reach `reach` under `visibility`.
#[cube]
fn window_start_limit(
    attended: usize,
    seq_q: usize,
    reach: usize,
    #[comptime] visibility: BandVisibility,
) -> usize {
    match comptime!(window_kind(visibility)) {
        WindowKind::Unbounded => 0usize.runtime(),
        WindowKind::Causal(window) => past(past(reach, seq_q), window),
        WindowKind::Recent(window) => past(attended, window),
    }
}

/// Union (`intersect == false`) or intersection (`intersect == true`) of visible keys across all
/// in-bounds queries in `[q_origin, q_origin + region_query_count)`.
///
/// Assumes `region_query_count > 0` and
/// `q_origin + region_query_count + queries_end + attended <= usize::MAX`.
#[cube]
#[allow(
    clippy::too_many_arguments,
    reason = "a box of queries is described by scalars"
)]
fn query_box_key_span(
    attended: usize,
    seq_q: usize,
    queries_end: usize,
    q_origin: usize,
    lookahead: &ComptimeOption<QueryLookahead>,
    #[comptime] region_query_count: usize,
    #[comptime] visibility: BandVisibility,
    #[comptime] intersect: bool,
) -> StepSpan {
    // Hot path: assumes `q_origin + region_query_count + queries_end + attended <= usize::MAX`;
    // runtime check omitted to avoid device-side traps on every query box.
    let in_bounds = past(seq_q, q_origin).min(region_query_count);
    let q_end = q_origin + in_bounds;
    let first_reach = q_origin + 1usize + queries_end;
    let last_reach = q_end + queries_end;
    let (start_reach, end_reach) = if intersect {
        (last_reach, first_reach)
    } else {
        (first_reach, last_reach)
    };
    let span_start = window_start_limit(attended, seq_q, start_reach, visibility);
    let end_reach = box_end_reach(
        lookahead,
        end_reach,
        q_origin,
        in_bounds,
        queries_end,
        attended,
        intersect,
    );
    let span_end = select(
        in_bounds > 0,
        seen_below_limit(attended, seq_q, end_reach, visibility),
        0usize,
    );
    StepSpan::new(span_start, span_end)
}

/// Union of visible keys for the in-bounds queries in `[q_origin, q_origin + region_query_count)`.
///
/// Assumes `region_query_count > 0` and
/// `q_origin + region_query_count + queries_end + attended <= usize::MAX`.
#[cube]
#[allow(
    clippy::too_many_arguments,
    reason = "a box of queries is described by scalars"
)]
fn visible_key_span(
    attended: usize,
    seq_q: usize,
    queries_end: usize,
    q_origin: usize,
    lookahead: &ComptimeOption<QueryLookahead>,
    #[comptime] region_query_count: usize,
    #[comptime] visibility: BandVisibility,
) -> StepSpan {
    query_box_key_span(
        attended,
        seq_q,
        queries_end,
        q_origin,
        lookahead,
        region_query_count,
        visibility,
        false,
    )
}

/// Intersection of visible keys across all in-bounds queries in
/// `[q_origin, q_origin + region_query_count)` when no explicit mask is present.
///
/// Assumes `region_query_count > 0` and
/// `q_origin + region_query_count + queries_end + attended <= usize::MAX`.
#[cube]
#[allow(
    clippy::too_many_arguments,
    reason = "a box of queries is described by scalars"
)]
fn seen_by_all_key_span(
    attended: usize,
    seq_q: usize,
    queries_end: usize,
    q_origin: usize,
    lookahead: &ComptimeOption<QueryLookahead>,
    #[comptime] region_query_count: usize,
    #[comptime] visibility: BandVisibility,
    #[comptime] has_mask: bool,
) -> StepSpan {
    if has_mask {
        StepSpan::empty()
    } else {
        query_box_key_span(
            attended,
            seq_q,
            queries_end,
            q_origin,
            lookahead,
            region_query_count,
            visibility,
            true,
        )
    }
}

/// First query position in `0..seq_q` that can see key `s_origin` under `visibility`.
///
/// Assumes `s_origin + seq_q <= usize::MAX`.
#[cube]
fn visible_query_start(
    seq_q: usize,
    queries_end: usize,
    s_origin: usize,
    #[comptime] visibility: BandVisibility,
) -> usize {
    if visibility.is_causal() {
        past(s_origin + seq_q, queries_end)
    } else {
        0usize.runtime()
    }
}

/// Exclusive upper query limit under [`BandVisibility::Window`] for a key box ending at
/// `s_last` with capped window `window`.
///
/// Assumes `s_last + seq_q + queries_end <= usize::MAX`.
#[cube]
fn windowed_query_end(
    seq_q: usize,
    queries_end: usize,
    s_last: usize,
    #[comptime] window: usize,
) -> usize {
    let clamped_window = queries_end.min(window);
    seq_q.min(past(s_last + seq_q + clamped_window, queries_end))
}

/// Exclusive upper bound on query positions in `0..seq_q` that can see `s_last` under
/// `visibility`, before checking whether the key region has any attended key.
///
/// Assumes `s_last + seq_q + queries_end <= usize::MAX`.
#[cube]
fn visible_query_end_raw(
    attended: usize,
    seq_q: usize,
    queries_end: usize,
    s_last: usize,
    #[comptime] visibility: BandVisibility,
) -> usize {
    match comptime!(window_kind(visibility)) {
        WindowKind::Unbounded => seq_q,
        WindowKind::Causal(window) => windowed_query_end(seq_q, queries_end, s_last, window),
        WindowKind::Recent(window) => select(s_last >= past(attended, window), seq_q, 0usize),
    }
}

/// Union of queries in `0..seq_q` that see at least one attended key in
/// `[s_origin, s_origin + region_key_count)`.
///
/// Assumes `region_key_count > 0` and
/// `s_origin.max(attended) + seq_q + queries_end <= usize::MAX`.
#[cube]
fn visible_query_span(
    attended: usize,
    seq_q: usize,
    queries_end: usize,
    s_origin: usize,
    #[comptime] region_key_count: usize,
    #[comptime] visibility: BandVisibility,
) -> StepSpan {
    // Hot path: assumes `s_origin.max(attended) + seq_q + queries_end <= usize::MAX`; runtime
    // check omitted to avoid device-side traps on every key box.
    let in_bounds = past(attended, s_origin).min(region_key_count);
    let s_last = s_origin + past(in_bounds, 1usize);
    let q_first = visible_query_start(seq_q, queries_end, s_origin, visibility);
    let q_end_raw = visible_query_end_raw(attended, seq_q, queries_end, s_last, visibility);
    let q_end = select(in_bounds > 0, q_end_raw, 0usize);
    StepSpan::new(q_first, q_end)
}

/// Upper bound on key steps spanned by a causal sliding window of `window` keys across
/// `region_query_count` queries, capped by `attended_steps`.
///
/// Assumes `window > 0`, `window <= u32::MAX as usize`, `region_query_count > 0`, and
/// `keys_per_step > 0`.
#[cube]
fn max_windowed_key_steps(
    attended_steps: usize,
    #[comptime] region_query_count: usize,
    #[comptime] keys_per_step: usize,
    #[comptime] window: usize,
) -> usize {
    let max_span = comptime!(
        window
            .saturating_add(region_query_count - 1)
            .saturating_add(keys_per_step - 1)
            .div_ceil(keys_per_step)
            .min(u32::MAX as usize)
    );
    attended_steps.min(max_span)
}

/// Key steps covering the last `window` of `attended` keys.
///
/// Assumes `window > 0`, `window <= u32::MAX as usize`, `keys_per_step > 0`, and
/// `attended + (keys_per_step - 1) <= usize::MAX`.
#[cube]
fn recent_key_steps(
    attended: usize,
    #[comptime] keys_per_step: usize,
    #[comptime] window: usize,
) -> usize {
    let span = StepSpan::new(past(attended, window), attended);
    span.steps_of_position_count(keys_per_step).step_count
}

/// Tight upper bound on `visible_key_span(...).steps_of_position_count(keys_per_step).step_count`
/// over all query boxes of `region_query_count` queries on a sequence attending `attended` keys.
///
/// Assumes `attended <= u32::MAX as usize`, `region_query_count > 0`, `keys_per_step > 0`, and
/// `attended + (keys_per_step - 1) <= usize::MAX`.
#[cube]
fn max_visible_key_steps(
    attended: usize,
    #[comptime] region_query_count: usize,
    #[comptime] keys_per_step: usize,
    #[comptime] visibility: BandVisibility,
) -> usize {
    // Hot path: assumes `attended <= u32::MAX as usize` and
    // `attended + (keys_per_step - 1) <= usize::MAX`; runtime checks omitted to avoid device-side
    // traps on every sequence bound.
    let attended_steps = attended.div_ceil(keys_per_step);
    match comptime!(window_kind(visibility)) {
        WindowKind::Unbounded => attended_steps,
        WindowKind::Causal(window) => {
            max_windowed_key_steps(attended_steps, region_query_count, keys_per_step, window)
        }
        WindowKind::Recent(window) => recent_key_steps(attended, keys_per_step, window),
    }
}

/// Local interleaved step index at or past `global_step`, clamped to `step_count`.
///
/// Assumes `turn_count > 0` and `past(global_step, first_global_step) + (turn_count - 1) <=
/// usize::MAX`.
#[cube]
fn local_step_at(
    global_step: usize,
    first_global_step: usize,
    step_count: usize,
    #[comptime] turn_count: usize,
) -> usize {
    past(global_step, first_global_step)
        .div_ceil(turn_count)
        .min(step_count)
}

/// Partition `step_count` local steps starting at `first_global_step` (interleaved by `turn_count`)
/// against `seen_by_all` at step width `region_key_count`.
///
/// Assumes `region_key_count > 0`, `turn_count > 0`, `seen_by_all` is normalized,
/// `seen_by_all.end + (region_key_count - 1) <= usize::MAX`,
/// `seen_by_all.end.div_ceil(region_key_count) + (turn_count - 1) <= usize::MAX`, and
/// `has_leading_mask` is true whenever `seen_by_all.start > 0`.
#[cube]
fn step_split_compute(
    seen_by_all: &StepSpan,
    first_global_step: usize,
    step_count: usize,
    #[comptime] region_key_count: usize,
    #[comptime] turn_count: usize,
    #[comptime] has_leading_mask: bool,
) -> StepSplit {
    let end_unmasked_global = seen_by_all.end / region_key_count;
    let k_end = local_step_at(
        end_unmasked_global,
        first_global_step,
        step_count,
        turn_count,
    );
    let k_start = if has_leading_mask {
        local_step_at(
            seen_by_all.start.div_ceil(region_key_count),
            first_global_step,
            step_count,
            turn_count,
        )
    } else {
        0usize.runtime()
    };
    let unmasked_count = past(k_end, k_start);
    let leading_masked_count = select(unmasked_count > 0, k_start, 0usize);
    let trailing_masked_count = step_count - leading_masked_count - unmasked_count;

    StepSplit {
        leading_masked_count,
        unmasked_count,
        trailing_masked_count,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::TestRuntime;

    #[cube(harness)]
    fn harness_key_span_new(start: u32, end: u32) -> (u32, u32) {
        let span = StepSpan::new(start as usize, end as usize);
        (span.start as u32, span.end as u32)
    }

    #[cube(harness)]
    fn harness_key_span_empty() -> (u32, u32) {
        let span = StepSpan::empty();
        (span.start as u32, span.end as u32)
    }

    #[cube(harness)]
    fn harness_key_span_contains_range(start: u32, end: u32, origin: u32, count: u32) -> u32 {
        let contained = StepSpan::new(start as usize, end as usize)
            .contains_range(origin as usize, count as usize);
        select(contained, 1u32, 0u32)
    }

    #[cube(harness)]
    fn harness_key_span_steps(start: u32, end: u32, #[comptime] step: usize) -> (u32, u32) {
        let range = StepSpan::new(start as usize, end as usize).steps_of_position_count(step);
        (range.first_step as u32, range.step_count as u32)
    }

    #[cube(harness)]
    fn harness_key_span_relative_to(start: u32, end: u32, origin: u32, len: u32) -> (u32, u32) {
        let rel =
            StepSpan::new(start as usize, end as usize).relative_to(origin as usize, len as usize);
        (rel.start as u32, rel.end as u32)
    }

    #[cube(harness)]
    fn harness_step_range_new(first_step: u32, step_count: u32) -> (u32, u32) {
        let range = StepRange::new(first_step as usize, step_count as usize);
        (range.first_step as u32, range.step_count as u32)
    }

    #[cube(harness)]
    fn harness_step_range_slice(
        first_step: u32,
        step_count: u32,
        offset: u32,
        max_steps: u32,
    ) -> (u32, u32) {
        let sliced = StepRange::new(first_step as usize, step_count as usize)
            .slice(offset as usize, max_steps as usize);
        (sliced.first_step as u32, sliced.step_count as u32)
    }

    #[cube(harness)]
    fn harness_interleaved_turn(
        first_step: u32,
        step_count: u32,
        cube_index: u32,
        #[comptime] turn_count: usize,
    ) -> (u32, u32, u32, u32, u32) {
        let turn = StepRange::new(first_step as usize, step_count as usize)
            .interleaved_turn(cube_index as usize, turn_count);
        (
            turn.walk_start as u32,
            turn.first_global_step as u32,
            turn.step_count as u32,
            turn.cube_slot as u32,
            turn.active_cube_count as u32,
        )
    }

    #[cube(harness)]
    fn harness_raw_step_range_interleaved_turn(
        first_step: u32,
        step_count: u32,
        cube_index: u32,
        #[comptime] turn_count: usize,
    ) -> (u32, u32, u32, u32, u32) {
        let range = StepRange {
            first_step: first_step as usize,
            step_count: step_count as usize,
        };
        let turn = range.interleaved_turn(cube_index as usize, turn_count);
        (
            turn.walk_start as u32,
            turn.first_global_step as u32,
            turn.step_count as u32,
            turn.cube_slot as u32,
            turn.active_cube_count as u32,
        )
    }

    #[cube(harness)]
    fn harness_has_unmasked_step_unmasked(
        #[comptime] visibility: BandVisibility,
        #[comptime] step_key_count: usize,
    ) -> u32 {
        let visible = VisibleSteps::of_keys(100u32, 8u32, visibility);
        let has = visible.has_unmasked_step_of_key_count(step_key_count);
        select(comptime!(has), 1u32, 0u32)
    }

    #[cube(harness)]
    fn harness_can_have_unmasked_step_with_mask(
        #[comptime] visibility: BandVisibility,
        #[comptime] step_key_count: usize,
    ) -> u32 {
        let has = comptime!(can_have_unmasked_step(true, visibility, step_key_count));
        select(has, 1u32, 0u32)
    }

    #[cube(harness)]
    fn harness_visible_keys_sees(
        attended: u32,
        seq_q: u32,
        query: u32,
        key: u32,
        #[comptime] visibility: BandVisibility,
    ) -> u32 {
        let visible = VisibleSteps::of_keys(attended, seq_q, visibility);
        select(visible.sees(0u32, query, key), 1u32, 0u32)
    }

    #[cube(harness)]
    fn harness_visible_key_span(
        attended: u32,
        seq_q: u32,
        queries_end: u32,
        q_origin: u32,
        #[comptime] region_q: usize,
        #[comptime] visibility: BandVisibility,
    ) -> (u32, u32) {
        let lookahead = ComptimeOption::new_None();
        let span = visible_key_span(
            attended as usize,
            seq_q as usize,
            queries_end as usize,
            q_origin as usize,
            &lookahead,
            region_q,
            visibility,
        );
        (span.start as u32, span.end as u32)
    }

    #[cube(harness)]
    fn harness_seen_by_all_key_span(
        attended: u32,
        seq_q: u32,
        queries_end: u32,
        q_origin: u32,
        #[comptime] region_q: usize,
        #[comptime] visibility: BandVisibility,
        #[comptime] has_mask: bool,
    ) -> (u32, u32) {
        let lookahead = ComptimeOption::new_None();
        let span = seen_by_all_key_span(
            attended as usize,
            seq_q as usize,
            queries_end as usize,
            q_origin as usize,
            &lookahead,
            region_q,
            visibility,
            has_mask,
        );
        (span.start as u32, span.end as u32)
    }

    #[cube(harness)]
    fn harness_visible_query_span(
        attended: u32,
        seq_q: u32,
        queries_end: u32,
        s_origin: u32,
        #[comptime] region_k: usize,
        #[comptime] visibility: BandVisibility,
    ) -> (u32, u32) {
        let span = visible_query_span(
            attended as usize,
            seq_q as usize,
            queries_end as usize,
            s_origin as usize,
            region_k,
            visibility,
        );
        (span.start as u32, span.end as u32)
    }

    #[cube(harness)]
    fn harness_step_split(
        seen_start: u32,
        seen_end: u32,
        first_global_step: u32,
        step_count: u32,
        #[comptime] region_key_count: usize,
        #[comptime] turn_count: usize,
        #[comptime] has_leading_mask: bool,
    ) -> (u32, u32, u32) {
        let split = step_split_compute(
            &StepSpan::new(seen_start as usize, seen_end as usize),
            first_global_step as usize,
            step_count as usize,
            region_key_count,
            turn_count,
            has_leading_mask,
        );
        (
            split.leading_masked_count as u32,
            split.unmasked_count as u32,
            split.trailing_masked_count as u32,
        )
    }

    #[cube(harness)]
    fn harness_step_split_masked_count(leading: u32, unmasked: u32, trailing: u32) -> u32 {
        let split = StepSplit {
            leading_masked_count: leading as usize,
            unmasked_count: unmasked as usize,
            trailing_masked_count: trailing as usize,
        };
        split.masked_count() as u32
    }

    #[cube(harness)]
    fn harness_max_visible_key_steps(
        attended: u32,
        #[comptime] region_q: usize,
        #[comptime] keys_per_step: usize,
        #[comptime] visibility: BandVisibility,
    ) -> u32 {
        max_visible_key_steps(attended as usize, region_q, keys_per_step, visibility) as u32
    }

    #[test]
    fn key_span_new_preserves_non_empty_bounds() {
        assert_eq!(harness_key_span_new::harness::<TestRuntime>(5, 12), (5, 12));
    }

    #[test]
    fn key_span_new_collapses_empty_bounds() {
        assert_eq!(harness_key_span_new::harness::<TestRuntime>(7, 7), (0, 0));
    }

    #[test]
    fn key_span_new_collapses_inverted_bounds() {
        assert_eq!(harness_key_span_new::harness::<TestRuntime>(15, 4), (0, 0));
    }

    #[test]
    fn key_span_empty_is_zero_to_zero() {
        assert_eq!(harness_key_span_empty::harness::<TestRuntime>(), (0, 0));
    }

    #[test]
    fn key_span_contains_range_accepts_contained_subrange() {
        assert_eq!(
            harness_key_span_contains_range::harness::<TestRuntime>(16, 64, 16, 48),
            1
        );
    }

    #[test]
    fn key_span_contains_range_rejects_range_starting_before_span() {
        assert_eq!(
            harness_key_span_contains_range::harness::<TestRuntime>(16, 64, 15, 16),
            0
        );
    }

    #[test]
    fn key_span_contains_range_rejects_range_overhanging_end() {
        assert_eq!(
            harness_key_span_contains_range::harness::<TestRuntime>(16, 64, 48, 17),
            0
        );
    }

    #[test]
    fn key_span_contains_range_rejects_empty_span() {
        assert_eq!(
            harness_key_span_contains_range::harness::<TestRuntime>(0, 0, 0, 1),
            0
        );
    }

    #[test]
    fn key_span_steps_maps_empty_span_to_empty_range() {
        assert_eq!(
            harness_key_span_steps::harness::<TestRuntime>(0, 0, 16),
            (0, 0)
        );
    }

    #[test]
    fn key_span_steps_maps_aligned_span() {
        assert_eq!(
            harness_key_span_steps::harness::<TestRuntime>(32, 96, 16),
            (2, 4)
        );
    }

    #[test]
    fn key_span_steps_maps_unaligned_span() {
        assert_eq!(
            harness_key_span_steps::harness::<TestRuntime>(19, 53, 16),
            (1, 3)
        );
    }

    #[test]
    fn key_span_relative_to_clips_span_wholly_before_window() {
        assert_eq!(
            harness_key_span_relative_to::harness::<TestRuntime>(0, 64, 64, 64),
            (0, 0)
        );
    }

    #[test]
    fn key_span_relative_to_clips_span_straddling_start() {
        assert_eq!(
            harness_key_span_relative_to::harness::<TestRuntime>(30, 80, 64, 64),
            (0, 16)
        );
    }

    #[test]
    fn key_span_relative_to_shifts_interior_span() {
        assert_eq!(
            harness_key_span_relative_to::harness::<TestRuntime>(70, 100, 64, 64),
            (6, 36)
        );
    }

    #[test]
    fn key_span_relative_to_clips_span_straddling_end() {
        assert_eq!(
            harness_key_span_relative_to::harness::<TestRuntime>(100, 150, 64, 64),
            (36, 64)
        );
    }

    #[test]
    fn key_span_relative_to_clips_span_wholly_past_window() {
        assert_eq!(
            harness_key_span_relative_to::harness::<TestRuntime>(128, 200, 64, 64),
            (0, 0)
        );
    }

    #[test]
    fn step_range_new_preserves_non_empty_range() {
        assert_eq!(harness_step_range_new::harness::<TestRuntime>(9, 4), (9, 4));
    }

    #[test]
    fn step_range_new_collapses_zero_step_count() {
        assert_eq!(harness_step_range_new::harness::<TestRuntime>(9, 0), (0, 0));
    }

    #[test]
    fn step_range_slice_takes_interior_slice() {
        assert_eq!(
            harness_step_range_slice::harness::<TestRuntime>(100, 10, 3, 4),
            (103, 4)
        );
    }

    #[test]
    fn step_range_slice_clips_tail_to_remaining_steps() {
        assert_eq!(
            harness_step_range_slice::harness::<TestRuntime>(100, 10, 8, 5),
            (108, 2)
        );
    }

    #[test]
    fn step_range_slice_is_empty_when_offset_past_end() {
        assert_eq!(
            harness_step_range_slice::harness::<TestRuntime>(100, 10, 10, 5),
            (0, 0)
        );
    }

    #[test]
    fn step_range_slice_is_empty_when_max_steps_is_zero() {
        assert_eq!(
            harness_step_range_slice::harness::<TestRuntime>(100, 10, 3, 0),
            (0, 0)
        );
    }

    #[test]
    fn step_range_slice_handles_u32_max_offset_without_overflow() {
        assert_eq!(
            harness_step_range_slice::harness::<TestRuntime>(100, 10, u32::MAX, 5),
            (0, 0)
        );
    }

    #[test]
    fn interleaved_turn_handles_empty_range() {
        for cube in 0..8u32 {
            assert_eq!(
                harness_interleaved_turn::harness::<TestRuntime>(0, 0, cube, 8),
                (0, cube, 0, cube, 1)
            );
        }
    }

    #[test]
    fn interleaved_turn_handles_unnormalized_empty_range() {
        for cube in 0..7u32 {
            assert_eq!(
                harness_raw_step_range_interleaved_turn::harness::<TestRuntime>(13, 0, cube, 7),
                (0, cube, 0, cube, 1)
            );
        }
    }

    /// Window exceeding `u32::MAX` on 64-bit hosts (`1 << 32`), catching both raw `as u32`
    /// truncation to `0` and `u32` wraparound after capping to `u32::MAX`.
    const OVERSIZED_WINDOW_KEY_COUNT: NonZeroUsize =
        NonZeroUsize::new((u32::MAX as usize).saturating_add(1)).unwrap();

    fn assert_interleaved_partition(
        first_step: u32,
        step_count: u32,
        turns: usize,
        expected_active: u32,
    ) {
        let mut covered = Vec::new();
        let mut slots = Vec::new();
        for c in 0..turns as u32 {
            let (walk_start, first_global, count, slot, active) =
                harness_interleaved_turn::harness::<TestRuntime>(first_step, step_count, c, turns);
            slots.push(slot);
            assert_eq!(active, expected_active);
            assert_eq!(first_global, c + walk_start * turns as u32);
            assert_eq!(count > 0, slot < active);
            for k in 0..count {
                covered.push(first_global + k * turns as u32);
            }
        }
        slots.sort_unstable();
        assert_eq!(slots, (0..turns as u32).collect::<Vec<_>>());
        covered.sort_unstable();
        assert_eq!(
            covered,
            (first_step..first_step + step_count).collect::<Vec<_>>()
        );
    }

    #[test]
    fn interleaved_turn_partitions_unaligned_power_of_two_turns() {
        assert_interleaved_partition(13, 19, 8, 8);
    }

    #[test]
    fn interleaved_turn_partitions_non_power_of_two_turns_with_fewer_steps_than_turns() {
        assert_interleaved_partition(16_259, 5, 7, 5);
    }

    #[test]
    fn has_unmasked_step_is_true_for_attended_without_mask() {
        assert_eq!(
            harness_has_unmasked_step_unmasked::harness::<TestRuntime>(BandVisibility::All, 16),
            1
        );
    }

    #[test]
    fn has_unmasked_step_is_true_for_causal_without_mask() {
        assert_eq!(
            harness_has_unmasked_step_unmasked::harness::<TestRuntime>(
                BandVisibility::Causal {
                    anchor: BandAnchor::Last,
                },
                16
            ),
            1
        );
    }

    #[test]
    fn has_unmasked_step_is_false_when_window_narrower_than_step() {
        let windowed = BandVisibility::Window {
            window_count: NonZeroUsize::new(15).unwrap(),
            anchor: BandAnchor::Last,
        };
        assert_eq!(
            harness_has_unmasked_step_unmasked::harness::<TestRuntime>(windowed, 16),
            0
        );
    }

    #[test]
    fn has_unmasked_step_is_true_when_window_equals_step() {
        let windowed = BandVisibility::Window {
            window_count: NonZeroUsize::new(16).unwrap(),
            anchor: BandAnchor::Last,
        };
        assert_eq!(
            harness_has_unmasked_step_unmasked::harness::<TestRuntime>(windowed, 16),
            1
        );
    }

    #[test]
    fn has_unmasked_step_is_false_when_explicit_mask_is_present() {
        assert_eq!(
            harness_can_have_unmasked_step_with_mask::harness::<TestRuntime>(
                BandVisibility::All,
                16
            ),
            0
        );
    }

    #[test]
    fn visible_key_span_covers_all_attended_keys_for_attended_visibility() {
        assert_eq!(
            harness_visible_key_span::harness::<TestRuntime>(
                300,
                8,
                300,
                0,
                16,
                BandVisibility::All
            ),
            (0, 300)
        );
    }

    #[test]
    fn visible_key_span_clips_upper_end_for_causal_visibility() {
        let causal = BandVisibility::Causal {
            anchor: BandAnchor::First,
        };
        assert_eq!(
            harness_visible_key_span::harness::<TestRuntime>(300, 64, 64, 16, 16, causal),
            (0, 32)
        );
    }

    #[test]
    fn visible_key_span_clamps_recent_window() {
        let recent = BandVisibility::Trailing {
            window_count: NonZeroUsize::new(2048).unwrap(),
        };
        assert_eq!(
            harness_visible_key_span::harness::<TestRuntime>(262_144, 8, 262_144, 0, 8, recent),
            (260_096, 262_144)
        );
    }

    #[test]
    fn visible_key_span_keeps_all_keys_when_recent_window_exceeds_attended() {
        let recent = BandVisibility::Trailing {
            window_count: NonZeroUsize::new(2048).unwrap(),
        };
        assert_eq!(
            harness_visible_key_span::harness::<TestRuntime>(500, 8, 500, 0, 8, recent),
            (0, 500)
        );
    }

    #[test]
    fn visible_key_span_is_empty_when_recent_attended_is_zero() {
        let recent = BandVisibility::Trailing {
            window_count: NonZeroUsize::new(2048).unwrap(),
        };
        assert_eq!(
            harness_visible_key_span::harness::<TestRuntime>(0, 8, 0, 0, 8, recent),
            (0, 0)
        );
    }

    #[test]
    fn visible_key_span_clamps_windowed_last() {
        let windowed_last = BandVisibility::Window {
            window_count: NonZeroUsize::new(53).unwrap(),
            anchor: BandAnchor::Last,
        };
        assert_eq!(
            harness_visible_key_span::harness::<TestRuntime>(300, 8, 300, 0, 16, windowed_last),
            (240, 300)
        );
    }

    #[test]
    fn visible_key_span_clamps_windowed_first() {
        let windowed_first = BandVisibility::Window {
            window_count: NonZeroUsize::new(53).unwrap(),
            anchor: BandAnchor::First,
        };
        assert_eq!(
            harness_visible_key_span::harness::<TestRuntime>(300, 200, 200, 80, 16, windowed_first),
            (28, 96)
        );
    }

    #[test]
    fn visible_key_span_is_empty_when_windowed_first_passes_attended() {
        let windowed_first = BandVisibility::Window {
            window_count: NonZeroUsize::new(53).unwrap(),
            anchor: BandAnchor::First,
        };
        assert_eq!(
            harness_visible_key_span::harness::<TestRuntime>(
                100,
                200,
                200,
                160,
                16,
                windowed_first
            ),
            (0, 0)
        );
    }

    #[test]
    fn visible_key_span_is_empty_for_out_of_bounds_query_origin() {
        let windowed_last = BandVisibility::Window {
            window_count: NonZeroUsize::new(53).unwrap(),
            anchor: BandAnchor::Last,
        };
        assert_eq!(
            harness_visible_key_span::harness::<TestRuntime>(300, 8, 300, 8, 16, windowed_last),
            (0, 0)
        );
    }

    #[test]
    fn visible_key_span_handles_oversized_windowed_window() {
        let windowed = BandVisibility::Window {
            window_count: OVERSIZED_WINDOW_KEY_COUNT,
            anchor: BandAnchor::Last,
        };
        assert_eq!(
            harness_visible_key_span::harness::<TestRuntime>(300, 8, 300, 0, 16, windowed),
            (0, 300)
        );
    }

    #[test]
    fn visible_key_span_handles_oversized_recent_window() {
        let recent = BandVisibility::Trailing {
            window_count: OVERSIZED_WINDOW_KEY_COUNT,
        };
        assert_eq!(
            harness_visible_key_span::harness::<TestRuntime>(300, 8, 300, 0, 16, recent),
            (0, 300)
        );
    }

    #[test]
    fn seen_by_all_key_span_returns_windowed_interior() {
        let windowed = BandVisibility::Window {
            window_count: NonZeroUsize::new(53).unwrap(),
            anchor: BandAnchor::Last,
        };
        assert_eq!(
            harness_seen_by_all_key_span::harness::<TestRuntime>(
                300, 8, 300, 0, 16, windowed, false
            ),
            (247, 293)
        );
    }

    #[test]
    fn seen_by_all_key_span_returns_recent_interior() {
        let recent = BandVisibility::Trailing {
            window_count: NonZeroUsize::new(53).unwrap(),
        };
        assert_eq!(
            harness_seen_by_all_key_span::harness::<TestRuntime>(300, 8, 300, 0, 16, recent, false),
            (247, 300)
        );
    }

    #[test]
    fn seen_by_all_key_span_returns_causal_prefix() {
        let causal = BandVisibility::Causal {
            anchor: BandAnchor::Last,
        };
        assert_eq!(
            harness_seen_by_all_key_span::harness::<TestRuntime>(300, 8, 300, 0, 16, causal, false),
            (0, 293)
        );
    }

    #[test]
    fn seen_by_all_key_span_is_empty_when_masked() {
        let windowed = BandVisibility::Window {
            window_count: NonZeroUsize::new(53).unwrap(),
            anchor: BandAnchor::Last,
        };
        assert_eq!(
            harness_seen_by_all_key_span::harness::<TestRuntime>(
                300, 8, 300, 0, 16, windowed, true
            ),
            (0, 0)
        );
    }

    #[test]
    fn seen_by_all_key_span_handles_oversized_window() {
        let windowed = BandVisibility::Window {
            window_count: OVERSIZED_WINDOW_KEY_COUNT,
            anchor: BandAnchor::Last,
        };
        assert_eq!(
            harness_seen_by_all_key_span::harness::<TestRuntime>(
                300, 8, 300, 0, 16, windowed, false
            ),
            (0, 293)
        );
    }

    #[test]
    fn visible_query_span_covers_all_queries_for_attended() {
        assert_eq!(
            harness_visible_query_span::harness::<TestRuntime>(
                300,
                8,
                300,
                0,
                16,
                BandVisibility::All
            ),
            (0, 8)
        );
    }

    #[test]
    fn visible_query_span_clamps_lower_end_for_causal() {
        let causal = BandVisibility::Causal {
            anchor: BandAnchor::First,
        };
        assert_eq!(
            harness_visible_query_span::harness::<TestRuntime>(300, 64, 64, 20, 16, causal),
            (20, 64)
        );
    }

    #[test]
    fn visible_query_span_is_empty_when_key_box_before_windowed_last() {
        let windowed = BandVisibility::Window {
            window_count: NonZeroUsize::new(53).unwrap(),
            anchor: BandAnchor::Last,
        };
        assert_eq!(
            harness_visible_query_span::harness::<TestRuntime>(300, 8, 300, 224, 16, windowed),
            (0, 0)
        );
    }

    #[test]
    fn visible_query_span_clamps_upper_end_for_windowed_last() {
        let windowed = BandVisibility::Window {
            window_count: NonZeroUsize::new(53).unwrap(),
            anchor: BandAnchor::Last,
        };
        assert_eq!(
            harness_visible_query_span::harness::<TestRuntime>(300, 8, 300, 240, 1, windowed),
            (0, 1)
        );
    }

    #[test]
    fn visible_query_span_clamps_both_ends_for_windowed_first() {
        let windowed = BandVisibility::Window {
            window_count: NonZeroUsize::new(10).unwrap(),
            anchor: BandAnchor::First,
        };
        assert_eq!(
            harness_visible_query_span::harness::<TestRuntime>(300, 64, 64, 20, 4, windowed),
            (20, 33)
        );
    }

    #[test]
    fn visible_query_span_is_empty_when_key_box_before_recent_window() {
        let recent = BandVisibility::Trailing {
            window_count: NonZeroUsize::new(53).unwrap(),
        };
        assert_eq!(
            harness_visible_query_span::harness::<TestRuntime>(300, 8, 300, 0, 16, recent),
            (0, 0)
        );
    }

    #[test]
    fn visible_query_span_covers_all_queries_when_key_box_overlaps_recent_window() {
        let recent = BandVisibility::Trailing {
            window_count: NonZeroUsize::new(53).unwrap(),
        };
        assert_eq!(
            harness_visible_query_span::harness::<TestRuntime>(300, 8, 300, 240, 16, recent),
            (0, 8)
        );
    }

    #[test]
    fn visible_query_span_is_empty_for_out_of_bounds_key_origin() {
        assert_eq!(
            harness_visible_query_span::harness::<TestRuntime>(
                300,
                8,
                300,
                300,
                16,
                BandVisibility::All
            ),
            (0, 0)
        );
    }

    #[test]
    fn visible_query_span_handles_oversized_windowed_window() {
        let windowed = BandVisibility::Window {
            window_count: OVERSIZED_WINDOW_KEY_COUNT,
            anchor: BandAnchor::First,
        };
        assert_eq!(
            harness_visible_query_span::harness::<TestRuntime>(300, 64, 64, 20, 4, windowed),
            (20, 64)
        );
    }

    #[test]
    fn visible_query_span_handles_oversized_recent_window() {
        let recent = BandVisibility::Trailing {
            window_count: OVERSIZED_WINDOW_KEY_COUNT,
        };
        assert_eq!(
            harness_visible_query_span::harness::<TestRuntime>(300, 8, 300, 0, 16, recent),
            (0, 8)
        );
    }

    #[test]
    fn max_visible_key_steps_returns_all_steps_for_attended() {
        assert_eq!(
            harness_max_visible_key_steps::harness::<TestRuntime>(300, 16, 16, BandVisibility::All),
            19
        );
    }

    #[test]
    fn max_visible_key_steps_returns_all_steps_for_causal() {
        let causal = BandVisibility::Causal {
            anchor: BandAnchor::Last,
        };
        assert_eq!(
            harness_max_visible_key_steps::harness::<TestRuntime>(300, 16, 16, causal),
            19
        );
    }

    #[test]
    fn max_visible_key_steps_bounds_windowed_boxes() {
        let windowed = BandVisibility::Window {
            window_count: NonZeroUsize::new(53).unwrap(),
            anchor: BandAnchor::Last,
        };
        let bound = harness_max_visible_key_steps::harness::<TestRuntime>(300, 16, 16, windowed);
        for q_origin in (0..64u32).step_by(16) {
            let (start, end) = harness_visible_key_span::harness::<TestRuntime>(
                300, 64, 300, q_origin, 16, windowed,
            );
            let (_, step_count) = harness_key_span_steps::harness::<TestRuntime>(start, end, 16);
            assert!(
                step_count <= bound,
                "q_origin={q_origin}: steps={step_count} > bound={bound}"
            );
        }
    }

    #[test]
    fn max_visible_key_steps_matches_recent_step_count() {
        let recent = BandVisibility::Trailing {
            window_count: NonZeroUsize::new(53).unwrap(),
        };
        let bound = harness_max_visible_key_steps::harness::<TestRuntime>(300, 16, 16, recent);
        let (start, end) =
            harness_visible_key_span::harness::<TestRuntime>(300, 64, 300, 0, 16, recent);
        let (_, step_count) = harness_key_span_steps::harness::<TestRuntime>(start, end, 16);
        assert_eq!(step_count, bound);
    }

    #[test]
    fn max_visible_key_steps_handles_usize_max_window() {
        let windowed = BandVisibility::Window {
            window_count: NonZeroUsize::new(usize::MAX).unwrap(),
            anchor: BandAnchor::Last,
        };
        assert_eq!(
            harness_max_visible_key_steps::harness::<TestRuntime>(300, 16, 16, windowed),
            19
        );
    }

    #[test]
    fn visible_keys_sees_admits_recent_boundary_key() {
        let recent = BandVisibility::Trailing {
            window_count: NonZeroUsize::new(5).unwrap(),
        };
        assert_eq!(
            harness_visible_keys_sees::harness::<TestRuntime>(300, 8, 0, 295, recent),
            1
        );
    }

    #[test]
    fn visible_keys_sees_hides_key_before_recent_window() {
        let recent = BandVisibility::Trailing {
            window_count: NonZeroUsize::new(5).unwrap(),
        };
        assert_eq!(
            harness_visible_keys_sees::harness::<TestRuntime>(300, 8, 0, 294, recent),
            0
        );
    }

    #[test]
    fn visible_keys_sees_admits_windowed_boundary_key() {
        let windowed = BandVisibility::Window {
            window_count: NonZeroUsize::new(5).unwrap(),
            anchor: BandAnchor::Last,
        };
        assert_eq!(
            harness_visible_keys_sees::harness::<TestRuntime>(300, 8, 0, 288, windowed),
            1
        );
    }

    #[test]
    fn visible_keys_sees_hides_key_before_windowed_boundary() {
        let windowed = BandVisibility::Window {
            window_count: NonZeroUsize::new(5).unwrap(),
            anchor: BandAnchor::Last,
        };
        assert_eq!(
            harness_visible_keys_sees::harness::<TestRuntime>(300, 8, 0, 287, windowed),
            0
        );
    }

    #[test]
    fn visible_keys_sees_handles_oversized_recent_window() {
        let recent = BandVisibility::Trailing {
            window_count: OVERSIZED_WINDOW_KEY_COUNT,
        };
        assert_eq!(
            harness_visible_keys_sees::harness::<TestRuntime>(300, 8, 0, 0, recent),
            1
        );
    }

    #[test]
    fn visible_keys_sees_handles_oversized_windowed_visibility() {
        let windowed = BandVisibility::Window {
            window_count: OVERSIZED_WINDOW_KEY_COUNT,
            anchor: BandAnchor::Last,
        };
        assert_eq!(
            harness_visible_keys_sees::harness::<TestRuntime>(300, 8, 7, 0, windowed),
            1
        );
    }

    #[test]
    fn step_split_separates_leading_unmasked_and_trailing_segments() {
        assert_eq!(
            harness_step_split::harness::<TestRuntime>(247, 293, 15, 4, 16, 1, true),
            (1, 2, 1)
        );
    }

    #[test]
    fn step_split_collapses_leading_count_when_interior_has_no_whole_step() {
        assert_eq!(
            harness_step_split::harness::<TestRuntime>(250, 260, 15, 2, 16, 1, true),
            (0, 0, 2)
        );
    }

    #[test]
    fn step_split_puts_all_steps_in_trailing_when_seen_by_all_is_empty() {
        assert_eq!(
            harness_step_split::harness::<TestRuntime>(0, 0, 5, 4, 16, 1, true),
            (0, 0, 4)
        );
    }

    #[test]
    fn step_split_handles_interleaved_steps_without_leading_mask() {
        assert_eq!(
            harness_step_split::harness::<TestRuntime>(0, 293, 1, 4, 16, 7, false),
            (0, 3, 1)
        );
    }

    #[test]
    fn step_split_masked_count_sums_leading_and_trailing() {
        assert_eq!(
            harness_step_split_masked_count::harness::<TestRuntime>(2, 5, 3),
            5
        );
    }

    /// One sequence's eight queries, the last of `attended` keys, under `counts`: the union and
    /// the intersection of the keys the box of the first four sees, then whether query `query`
    /// sees key `key`.
    ///
    /// Its operands' leaves:
    /// - `counts`: the eight queries' counts, `[1, 8]`.
    /// - `out`: the union's start and end, the intersection's, then whether the key is seen.
    /// - `attended`: the keys the sequence attends.
    /// - `query`, `key`: the pair asked about.
    #[cube(launch)]
    fn lookahead_kernel(
        counts: OwnedTensor<u32>,
        out: &mut Tensor<u32>,
        attended: u32,
        query: u32,
        key: u32,
        #[comptime] visibility: BandVisibility,
    ) {
        let visible = VisibleSteps {
            attended,
            seq_q: 8u32,
            queries_end: attended,
            mask: ComptimeOption::new_None(),
            owner: ComptimeOption::new_None(),
            first_query: 0u32,
            distance_bias: ComptimeOption::new_None(),
            lookahead: ComptimeOption::new_Some(QueryLookahead {
                counts,
                sequence: 0usize.runtime(),
                first_query: 0u32,
            }),
            visibility,
        };
        let union = visible_key_span(
            attended as usize,
            8usize.runtime(),
            attended as usize,
            0usize.runtime(),
            &visible.lookahead,
            4usize,
            visibility,
        );
        let common = seen_by_all_key_span(
            attended as usize,
            8usize.runtime(),
            attended as usize,
            0usize.runtime(),
            &visible.lookahead,
            4usize,
            visibility,
            comptime!(visible.mask.is_some()),
        );
        out[0] = union.start as u32;
        out[1] = union.end as u32;
        out[2] = common.start as u32;
        out[3] = common.end as u32;
        out[4] = u32::cast_from(visible.sees(0u32, query, key));
    }

    /// [`lookahead_kernel`] over 100 keys, the eight queries at positions 92 to 99.
    fn run_lookahead(
        counts: [u32; 8],
        query: u32,
        key: u32,
        visibility: BandVisibility,
    ) -> Vec<u32> {
        let client = cubecl::test_device().client();
        let counts_buffer = client.create_from_slice(u32::as_bytes(&counts));
        let out = client.create_from_slice(u32::as_bytes(&[0; 5]));
        // SAFETY: each buffer holds the elements its shape states.
        let (counts_arg, out_arg) = unsafe {
            (
                TensorArg::from_raw_parts(counts_buffer, [8, 1].into(), [1, 8].into()),
                TensorArg::from_raw_parts(out.clone(), [1].into(), [5].into()),
            )
        };
        lookahead_kernel::launch(
            &client,
            CubeCount::new_single(),
            CubeDim::new_single(),
            counts_arg,
            out_arg,
            100,
            query,
            key,
            visibility,
        );
        u32::from_bytes(&client.read_one(out).expect("read back")).to_vec()
    }

    const CAUSAL_LAST: BandVisibility = BandVisibility::Causal {
        anchor: BandAnchor::Last,
    };

    #[test]
    fn a_lookahead_of_a_box_s_first_query_widens_its_union() {
        let out = run_lookahead([6, 0, 0, 0, 0, 0, 0, 0], 0, 0, CAUSAL_LAST);

        assert_eq!(&out[..2], &[0, 99]);
    }

    #[test]
    fn a_box_sees_in_common_what_its_narrowest_query_sees() {
        let out = run_lookahead([6, 0, 0, 0, 0, 0, 0, 0], 0, 0, CAUSAL_LAST);

        assert_eq!(&out[2..4], &[0, 94]);
    }

    #[test]
    fn a_lookahead_past_the_attended_keys_stops_at_them() {
        let out = run_lookahead([1000; 8], 0, 0, CAUSAL_LAST);

        assert_eq!(&out[..4], &[0, 100, 0, 100]);
    }

    #[test]
    fn a_query_sees_the_last_key_of_its_lookahead() {
        let out = run_lookahead([6, 0, 0, 0, 0, 0, 0, 0], 0, 98, CAUSAL_LAST);

        assert_eq!(out[4], 1);
    }

    #[test]
    fn a_query_sees_no_key_past_its_lookahead() {
        let out = run_lookahead([6, 0, 0, 0, 0, 0, 0, 0], 0, 99, CAUSAL_LAST);

        assert_eq!(out[4], 0);
    }

    #[test]
    fn a_lookahead_leaves_the_window_opening_at_its_query() {
        let windowed = BandVisibility::Window {
            window_count: NonZeroUsize::new(5).unwrap(),
            anchor: BandAnchor::Last,
        };
        let counts = [6, 0, 0, 0, 0, 0, 0, 0];

        let before = run_lookahead(counts, 0, 87, windowed);
        let opening = run_lookahead(counts, 0, 88, windowed);

        assert_eq!((before[4], opening[4], opening[0]), (0, 1, 88));
    }
}
