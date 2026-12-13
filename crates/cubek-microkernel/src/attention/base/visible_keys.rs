use crate::attention::{AttentionVisibility, B, G, Q, QueryPlacement, S};
use cubecl::tile::procedural::{
    MemoryValues, Procedural, Reads, Recipe, RecipeCoords, RecipeExpand,
};
use cubecl::tile::{Dimension, Partitioning, Region, Space, Tile};
use cubecl::{self as cubecl, cube, ir::Scope, prelude::*};

/// Half-open `[start, end)` range of key or query positions.
///
/// # Guarantees
///
/// Every instance returned by [`KeySpan::new`] or [`KeySpan::empty`] is normalized: either
/// `start < end`, or `start == 0 && end == 0`.
#[derive(CubeType, Clone, Copy, Debug, PartialEq, Eq)]
pub struct KeySpan {
    pub start: usize,
    pub end: usize,
}

#[cube]
impl KeySpan {
    /// Normalized half-open span `[start, end)`, collapsed to `0..0` when `start >= end`.
    pub fn new(start: usize, end: usize) -> KeySpan {
        let non_empty = start < end;
        KeySpan {
            start: select(non_empty, start, 0usize),
            end: select(non_empty, end, 0usize),
        }
    }

    /// Empty span `0..0`.
    pub fn empty() -> KeySpan {
        KeySpan {
            start: 0usize.runtime(),
            end: 0usize.runtime(),
        }
    }

    /// Whether every position in `[origin, origin + position_count)` lies inside `self`.
    ///
    /// # Assumptions
    ///
    /// `position_count > 0` and `origin + position_count` does not overflow `usize`.
    pub fn contains_range(&self, origin: usize, position_count: usize) -> bool {
        self.start <= origin && origin + position_count <= self.end
    }

    /// Intersection of `self` with `[origin, origin + position_count)`, shifted to `0..position_count`.
    ///
    /// # Assumptions
    ///
    /// `origin + position_count` does not overflow `usize`.
    ///
    /// # Guarantees
    ///
    /// Returns a normalized [`KeySpan`] with `end <= position_count`.
    pub fn relative_to(&self, origin: usize, position_count: usize) -> KeySpan {
        let clipped_start = past(self.start, origin).min(position_count);
        let clipped_end = past(self.end, origin).min(position_count);
        KeySpan::new(clipped_start, clipped_end)
    }

    /// Minimal [`StepRange`] of `position_count`-wide steps covering `self`.
    ///
    /// # Assumptions
    ///
    /// `position_count > 0` and `self` is normalized (`start < end` or `start == 0 && end == 0`).
    ///
    /// # Guarantees
    ///
    /// Returns an empty [`StepRange`] iff `self` is empty; otherwise returns the minimal covering
    /// range with `step_count >= 1`.
    pub fn steps_of_position_count(&self, #[comptime] position_count: usize) -> StepRange {
        let first_step = self.start / position_count;
        let end_step = self.end.div_ceil(position_count);
        StepRange::new(first_step, past(end_step, first_step))
    }
}

/// Contiguous half-open step slice `[first_step, first_step + step_count)` within a walk.
///
/// # Guarantees
///
/// Every instance returned by [`StepRange::new`] or [`StepRange::empty`] has `first_step == 0`
/// whenever `step_count == 0`.
#[derive(CubeType, Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepRange {
    pub first_step: usize,
    pub step_count: usize,
}

#[cube]
impl StepRange {
    /// Normalized step range starting at `first_step` for `step_count` steps, collapsing
    /// `first_step` to `0` when `step_count == 0`.
    pub fn new(first_step: usize, step_count: usize) -> StepRange {
        StepRange {
            first_step: select(step_count > 0, first_step, 0usize),
            step_count,
        }
    }

    /// Empty step range `0..0`.
    pub fn empty() -> StepRange {
        StepRange {
            first_step: 0usize.runtime(),
            step_count: 0usize.runtime(),
        }
    }

    /// Global step range for a virtual box-local slice `(offset, max_step_count)` of `self`.
    ///
    /// # Guarantees
    ///
    /// Returns a normalized [`StepRange`] contained in `self`, empty when `offset >= self.step_count`
    /// or `max_step_count == 0`.
    pub fn slice(&self, offset: usize, max_step_count: usize) -> StepRange {
        let taken = past(self.step_count, offset).min(max_step_count);
        StepRange::new(self.first_step + offset, taken)
    }

    /// Interleaved share of `self` for cube `cube_index` out of `turn_count` cubes taking steps in
    /// turns along `S`.
    ///
    /// # Assumptions
    ///
    /// `self` is normalized (`first_step == 0` when `step_count == 0`), `turn_count > 0`, and
    /// `cube_index < turn_count`.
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
    pub fn interleaved_turn(
        &self,
        cube_index: usize,
        #[comptime] turn_count: usize,
    ) -> InterleavedStepTurn {
        let end_step = self.first_step + self.step_count;
        let i_start = past(self.first_step, cube_index).div_ceil(turn_count);
        let i_end = past(end_step, cube_index).div_ceil(turn_count);
        let step_count = i_end - i_start;
        let walk_start = select(step_count > 0, i_start, 0usize);
        let first_global_step = cube_index + walk_start * turn_count;
        let phase = self.first_step % turn_count;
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

#[cube]
impl InterleavedStepTurn {
    /// This cube's local [`StepRange`] within its interleaved walk.
    pub fn walk_range(&self) -> StepRange {
        StepRange {
            first_step: self.walk_start,
            step_count: self.step_count,
        }
    }
}

/// Partition of a cube's local steps into leading masked, interior unmasked, and trailing masked
/// segments.
///
/// # Guarantees
///
/// Every instance returned by [`StepBias::split_steps`] satisfies
/// `leading_masked_count + unmasked_count + trailing_masked_count == step_count`.
#[derive(CubeType, Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepSplit {
    pub leading_masked_count: usize,
    pub unmasked_count: usize,
    pub trailing_masked_count: usize,
}

#[cube]
impl StepSplit {
    /// Total masked boundary steps (leading plus trailing).
    pub fn masked_count(&self) -> usize {
        self.leading_masked_count + self.trailing_masked_count
    }
}

/// Which keys a query sees, and the bias its scores are summed with: zero at a key it sees, the
/// minimum value elsewhere. A microkernel that holds a tile of scores sums the bias into it; one
/// that scores keys in its own registers asks [`sees`](VisibleKeys::sees). A query sees the first
/// `attended` keys; under [`Causal`](AttentionVisibility::Causal) none past its own position: query
/// `q` of `queries` sees key `s` where `s + queries ≤ q + queries_end`; under
/// [`Windowed`](AttentionVisibility::Windowed) none `window` or more before it either, where `s +
/// queries + window > q + queries_end`; under [`Recent`](AttentionVisibility::Recent) the last
/// `window` of them, where `s + window ≥ attended`; and, where there is a mask, none whose cell is
/// not zero.
#[derive(CubeType, Clone)]
pub struct VisibleKeys {
    /// Keys attended, a prefix of the buffers': none past it is read.
    pub attended: u32,
    pub seq_q: u32,
    /// The key position just past the last query: the attended keys' end where the queries are
    /// their last positions, `seq_q` where they are the first.
    pub queries_end: u32,
    /// The mask cut to the owner's sequence and key head: a key whose cell is not zero is hidden.
    pub mask: ComptimeOption<MemoryValues>,
    #[cube(comptime)]
    pub visibility: AttentionVisibility,
}

#[cube]
impl VisibleKeys {
    /// What the queries of `owner`'s sequence and key head see: its sequence's attended length
    /// ([`attended_length`](VisibleKeys::attended_length)); `queries` of them, or, where every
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
        #[comptime] visibility: AttentionVisibility,
    ) -> VisibleKeys {
        let sequence = owner.origin(B);
        let attended = VisibleKeys::attended_length(len, sequence, keys);
        let queries = query_ends
            .clone()
            .map::<u32, _>(|ends| {
                let run = VisibleKeys::capped_entry(sequence, ends.shape(0));
                let end = ends[run].min(queries);
                let mut start = 0u32;
                if run > 0 {
                    start = ends[run - 1].min(end);
                }
                end - start
            })
            .unwrap_or(queries);
        // A box that starts past its sequence's run holds no query, so it attends no key.
        let attended = query_ends
            .clone()
            .map::<u32, _>(|_| select(u32::cast_from(owner.origin(Q)) < queries, attended, 0u32))
            .unwrap_or(attended);
        let queries_end = match visibility.queries() {
            Some(QueryPlacement::First) => queries,
            Some(QueryPlacement::Last) | None => attended,
        };

        VisibleKeys {
            attended,
            seq_q: queries,
            queries_end,
            mask: mask.clone().map(|mask| mask.at(owner).values()),
            visibility,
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
        let entry = VisibleKeys::capped_entry(sequence, len.shape(0));
        len[entry * len.stride(0)].min(keys)
    }

    /// What `queries` see of the first `keys` keys, with no mask: a launch that states the keys
    /// as one count for every sequence, as the backward walks do.
    pub fn of_keys(
        keys: u32,
        queries: u32,
        #[comptime] visibility: AttentionVisibility,
    ) -> VisibleKeys {
        let queries_end = match visibility.queries() {
            Some(QueryPlacement::First) => queries,
            Some(QueryPlacement::Last) | None => keys,
        };

        VisibleKeys {
            attended: keys,
            seq_q: queries,
            queries_end,
            mask: ComptimeOption::new_None(),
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

    /// Whether a step of `step_key_count` keys can ever lie wholly inside the unmasked interior:
    /// true when no per-cell mask is present and any sliding window spans at least one whole step.
    ///
    /// # Assumptions
    ///
    /// `step_key_count > 0`.
    pub fn has_unmasked_step_of_key_count(
        &self,
        #[comptime] step_key_count: usize,
    ) -> comptime_type!(bool) {
        comptime!(
            self.mask.is_none()
                && self
                    .visibility
                    .window()
                    .is_none_or(|window| window.get() >= step_key_count)
        )
    }

    /// Smallest [`KeySpan`] covering every key visible to at least one in-bounds query among the
    /// first `region_query_count` queries of `region`.
    ///
    /// # Assumptions
    ///
    /// `region` spans `Q` and `region_query_count > 0`.
    ///
    /// # Guarantees
    ///
    /// Returns a normalized [`KeySpan`] with `end <= self.attended`; every key `k` where
    /// `self.sees(head, q, k)` holds for some in-bounds query `q` of `region` satisfies
    /// `start <= k < end`.
    pub fn visible_keys(&self, region: &Region, #[comptime] region_query_count: usize) -> KeySpan {
        visible_key_span(
            self.attended as usize,
            self.seq_q as usize,
            self.queries_end as usize,
            region.origin(Q),
            region_query_count,
            self.visibility,
        )
    }

    /// Largest [`KeySpan`] whose every key is visible to every in-bounds query among the first
    /// `region_query_count` queries of `region` with no explicit mask.
    ///
    /// # Assumptions
    ///
    /// `region` spans `Q` and `region_query_count > 0`.
    ///
    /// # Guarantees
    ///
    /// Returns [`KeySpan::empty`] when `self.mask.is_some()` or `region` starts at or past
    /// `self.seq_q`; otherwise returns a normalized [`KeySpan`] with `end <= self.attended` such
    /// that every key in `[start, end)` is seen by every in-bounds query of `region` on every
    /// head.
    pub fn seen_by_all(&self, region: &Region, #[comptime] region_query_count: usize) -> KeySpan {
        seen_by_all_key_span(
            self.attended as usize,
            self.seq_q as usize,
            self.queries_end as usize,
            region.origin(Q),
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
    /// `region` spans `Q`, `region_query_count > 0`, and `keys_per_step > 0`.
    ///
    /// # Guarantees
    ///
    /// Returns a normalized [`StepRange`] with
    /// `first_step + step_count <= self.attended.div_ceil(keys_per_step)` covering every key in
    /// [`visible_keys`](Self::visible_keys).
    pub fn key_steps(
        &self,
        region: &Region,
        #[comptime] region_query_count: usize,
        #[comptime] keys_per_step: usize,
    ) -> StepRange {
        self.visible_keys(region, region_query_count)
            .steps_of_position_count(keys_per_step)
    }

    /// Minimal [`StepRange`] of `queries_per_step`-wide query steps containing every in-bounds
    /// query that sees at least one attended key among the first `region_key_count` keys of
    /// `region`.
    ///
    /// # Assumptions
    ///
    /// `region` spans `S`, `region_key_count > 0`, and `queries_per_step > 0`.
    ///
    /// # Guarantees
    ///
    /// Returns a normalized [`StepRange`] with
    /// `first_step + step_count <= self.seq_q.div_ceil(queries_per_step)`.
    pub fn query_steps(
        &self,
        region: &Region,
        #[comptime] region_key_count: usize,
        #[comptime] queries_per_step: usize,
    ) -> StepRange {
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
    /// `region_query_count > 0` and `keys_per_step > 0`.
    ///
    /// # Guarantees
    ///
    /// For every query box of `region_query_count` queries on a sequence with `attended` keys,
    /// `visible.key_steps(region, region_query_count, keys_per_step).step_count <= result`.
    pub fn max_key_steps(
        attended: usize,
        #[comptime] region_query_count: usize,
        #[comptime] keys_per_step: usize,
        #[comptime] visibility: AttentionVisibility,
    ) -> usize {
        max_visible_key_steps(attended, region_query_count, keys_per_step, visibility)
    }

    /// The biases a walk over `region`'s keys sums its steps' scores with, over `partitioning`'s
    /// heads, queries and keys ([`StepBias`]): none on a step whose every key every in-bounds
    /// query of `region` sees, the visibility's on any other.
    ///
    /// # Assumptions
    ///
    /// `partitioning` spans `[G, Q, S]`, `region` spans `Q`, `region_query_count > 0`, and
    /// `step_key_count > 0`.
    ///
    /// # Guarantees
    ///
    /// Sets `unmasked` to `Some` iff `has_unmasked_step_of_key_count(step_key_count)` is true,
    /// sets `seen_by_all` to [`KeySpan::empty`] whenever `unmasked` is `None`, and sets
    /// `has_leading_mask` to `self.visibility.window().is_some()`.
    ///
    /// # Panics
    ///
    /// Panics at expansion time if `partitioning` does not span `[G, Q, S]`.
    pub fn step_bias<E: Numeric>(
        &self,
        partitioning: &Partitioning,
        region: &Region,
        #[comptime] region_query_count: usize,
        #[comptime] step_key_count: usize,
    ) -> StepBias {
        let has_unmasked = self.has_unmasked_step_of_key_count(step_key_count);
        let seen_by_all = if comptime!(has_unmasked) {
            self.seen_by_all(region, region_query_count)
        } else {
            KeySpan::empty()
        };
        StepBias {
            masked: self.bias::<E>(partitioning),
            unmasked: self.unmasked_bias::<E>(partitioning, has_unmasked),
            seen_by_all,
            has_leading_mask: comptime!(self.visibility.window().is_some()),
        }
    }

    /// Whether query `query` of head `head` in its key head's group sees key `key`.
    pub fn sees(&self, head: u32, query: u32, key: u32) -> bool {
        key < self.attended && self.placed_sees(query, key) && self.mask_shows(head, query, key)
    }
}

#[cube]
impl VisibleKeys {
    /// Zero bias tile for unmasked steps when `has_unmasked`, else none.
    fn unmasked_bias<E: Numeric>(
        &self,
        partitioning: &Partitioning,
        #[comptime] has_unmasked: bool,
    ) -> ComptimeOption<Tile> {
        if comptime!(has_unmasked) {
            ComptimeOption::new_Some(
                Procedural::zero::<E>(comptime!(partitioning.space().subspace(&[G, Q, S])))
                    .tile_in::<E>(partitioning),
            )
        } else {
            ComptimeOption::new_None()
        }
    }

    /// `sequence`, a sequence's entry of a tensor holding `entries`, read as the last past them.
    fn capped_entry(sequence: usize, entries: usize) -> usize {
        sequence.min(entries - 1)
    }

    /// Whether query `query` sees key `key` by their positions: under a causal visibility none
    /// past its own, and under a window none outside it.
    fn placed_sees(&self, query: u32, key: u32) -> bool {
        let mut seen = self.within_window(query, key);
        if comptime!(self.visibility.is_causal()) {
            seen = seen && key + self.seq_q <= query + self.queries_end;
        }
        seen
    }

    /// Whether key `key` lies in query `query`'s window, where the visibility has one: under a
    /// causal visibility fewer than `window` before the query, otherwise among the last `window`
    /// attended.
    fn within_window(&self, query: u32, key: u32) -> bool {
        let window = comptime!(self.visibility.window().map_or(0, |window| window.get()) as u32);
        let mut within = true;
        if comptime!(self.visibility.window().is_some()) {
            within = self.window_holds(query, key, window);
        }
        within
    }

    /// Whether key `key` lies in query `query`'s window of `window` keys.
    fn window_holds(&self, query: u32, key: u32, window: u32) -> bool {
        let mut holds = key + window >= self.attended;
        if comptime!(self.visibility.is_causal()) {
            holds = key + self.seq_q + window > query + self.queries_end;
        }
        holds
    }

    /// Whether the mask, where there is one, leaves key `key` seen by query `query` of head `head`.
    #[allow(
        clippy::clone_on_copy,
        reason = "the cube macro expands no dereference of a comptime option, only its clone"
    )]
    fn mask_shows(&self, head: u32, query: u32, key: u32) -> bool {
        self.mask
            .clone()
            .map::<bool, _>(|mask| VisibleKeys::cell_is_zero(&mask, head, query, key))
            .unwrap_or(true)
    }

    /// Whether `mask`'s cell of head `head`, query `query` and key `key` is zero.
    fn cell_is_zero(mask: &MemoryValues, head: u32, query: u32, key: u32) -> bool {
        let mut cell = Sequence::<u32>::new();
        cell.push(head);
        cell.push(query);
        cell.push(key);
        mask.read::<u32>(comptime!(vec![G, Q, S]), &cell) == 0
    }

    /// The bias over `space`, laid out as the scores it is summed into.
    fn bias_over<E: Numeric>(&self, partitioning: &Partitioning, #[comptime] space: Space) -> Tile {
        Procedural::new::<E, VisibleKeys>(
            space,
            VisibleKeys {
                attended: self.attended,
                seq_q: self.seq_q,
                queries_end: self.queries_end,
                mask: self.mask.clone(),
                visibility: comptime!(self.visibility),
            },
        )
        .tile_in::<E>(partitioning)
    }
}

#[cube]
impl<E: Numeric> Recipe<E> for VisibleKeys {
    fn evaluate(&self, coordinates: &RecipeCoords) -> E {
        let seen = self.sees(
            coordinates.along(G),
            coordinates.along(Q),
            coordinates.along(S),
        );

        select(seen, E::from_int(0), E::min_value())
    }
}

impl Reads for VisibleKeysExpand {
    fn reads(&self, _scope: &Scope, dimension: Dimension) -> bool {
        let masked = self.mask.is_some();
        dimension == S
            || ((self.visibility.is_causal() || masked) && dimension == Q)
            || (masked && dimension == G)
    }
}

/// The biases of a walk's steps ([`VisibleKeys::step_bias`]): a step that lies within
/// `seen_by_all`, which every in-bounds query of the walk's region sees, sums its scores with
/// `unmasked`, zero everywhere, which the softmax takes as no bias ([`Procedural::zero`]): the max
/// over the raw scores, scaled once a row, and each cell's exponential one multiply-add. Any other
/// step sums with `masked`, the visibility's, read at each cell. Under a sliding window, a walk's
/// steps split into leading masked, interior unmasked, and trailing masked segments
/// ([`split_steps`](Self::split_steps)).
///
/// # Assumptions
///
/// `masked`, and `unmasked` when present, span `[G, Q, S]`.
#[derive(CubeType, Clone)]
pub struct StepBias {
    pub masked: Tile,
    /// Zero bias for steps every in-bounds query of the walk's region sees whole; absent when a
    /// mask is present or a window is narrower than one step.
    pub unmasked: ComptimeOption<Tile>,
    /// Key span seen by every in-bounds query of the walk's region with no mask.
    pub seen_by_all: KeySpan,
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
            seen_by_all: KeySpan {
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
    /// `region_key_count > 0` and `turn_count > 0`.
    ///
    /// # Guarantees
    ///
    /// - `leading_masked_count + unmasked_count + trailing_masked_count == step_count`.
    /// - When `self.unmasked` is `None`, returns `leading_masked_count == 0` and
    ///   `unmasked_count == 0`.
    /// - Every local step `k` in `leading_masked_count..leading_masked_count + unmasked_count`
    ///   corresponds to global step `g = first_global_step + k * turn_count` whose key range
    ///   `[g * region_key_count, (g + 1) * region_key_count)` lies inside `self.seen_by_all`.
    pub fn split_steps(
        &self,
        first_global_step: usize,
        step_count: usize,
        #[comptime] region_key_count: usize,
        #[comptime] turn_count: usize,
    ) -> StepSplit {
        if comptime!(self.unmasked.is_none()) {
            StepSplit {
                leading_masked_count: 0usize.runtime(),
                unmasked_count: 0usize.runtime(),
                trailing_masked_count: step_count,
            }
        } else {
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
}

#[cube]
impl StepBias {
    fn window_unmasked(unmasked: &ComptimeOption<Tile>, region: &Region) -> ComptimeOption<Tile> {
        #[comptime]
        match unmasked {
            ComptimeOption::Some(unmasked) => ComptimeOption::new_Some(unmasked.at(region)),
            ComptimeOption::None => ComptimeOption::new_None(),
        }
    }
}

/// How far `value` lies past `start`: none where it does not.
#[cube]
fn past(value: usize, start: usize) -> usize {
    value.max(start) - start
}

/// Upper key limit (exclusive) visible to a query with reach `reach`.
#[cube]
fn seen_below_limit(
    attended: usize,
    seq_q: usize,
    reach: usize,
    #[comptime] visibility: AttentionVisibility,
) -> usize {
    if comptime!(visibility.is_causal()) {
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
    #[comptime] visibility: AttentionVisibility,
) -> usize {
    #[comptime]
    let window = visibility.window();
    match window {
        None => 0usize.runtime(),
        Some(window) => {
            if comptime!(visibility.is_causal()) {
                past(past(reach, seq_q), comptime!(window.get()))
            } else {
                past(attended, comptime!(window.get()))
            }
        }
    }
}

/// Union of visible keys for the in-bounds queries in `[q_origin, q_origin + region_query_count)`.
#[cube]
fn visible_key_span(
    attended: usize,
    seq_q: usize,
    queries_end: usize,
    q_origin: usize,
    #[comptime] region_query_count: usize,
    #[comptime] visibility: AttentionVisibility,
) -> KeySpan {
    let in_bounds = past(seq_q, q_origin).min(region_query_count);
    let q_end = q_origin + in_bounds;
    let vis_start =
        window_start_limit(attended, seq_q, q_origin + 1usize + queries_end, visibility);
    let vis_end = select(
        in_bounds > 0,
        seen_below_limit(attended, seq_q, q_end + queries_end, visibility),
        0usize,
    );
    KeySpan::new(vis_start, vis_end)
}

/// Intersection of visible keys across all in-bounds queries in
/// `[q_origin, q_origin + region_query_count)` when no explicit mask is present.
#[cube]
fn seen_by_all_key_span(
    attended: usize,
    seq_q: usize,
    queries_end: usize,
    q_origin: usize,
    #[comptime] region_query_count: usize,
    #[comptime] visibility: AttentionVisibility,
    #[comptime] has_mask: bool,
) -> KeySpan {
    if comptime!(has_mask) {
        KeySpan::empty()
    } else {
        let in_bounds = past(seq_q, q_origin).min(region_query_count);
        let q_end = q_origin + in_bounds;
        let all_start = window_start_limit(attended, seq_q, q_end + queries_end, visibility);
        let all_end = select(
            in_bounds > 0,
            seen_below_limit(attended, seq_q, q_origin + 1usize + queries_end, visibility),
            0usize,
        );
        KeySpan::new(all_start, all_end)
    }
}

/// Union of queries in `0..seq_q` that see at least one attended key in
/// `[s_origin, s_origin + region_key_count)`.
#[cube]
fn visible_query_span(
    attended: usize,
    seq_q: usize,
    queries_end: usize,
    s_origin: usize,
    #[comptime] region_key_count: usize,
    #[comptime] visibility: AttentionVisibility,
) -> KeySpan {
    let in_bounds = past(attended, s_origin).min(region_key_count);
    let s_last = s_origin + in_bounds.max(1usize) - 1usize;
    let q_first = if comptime!(visibility.is_causal()) {
        past(s_origin + seq_q, queries_end)
    } else {
        0usize.runtime()
    };
    #[comptime]
    let window = visibility.window();
    let q_end_raw = match window {
        None => seq_q,
        Some(window) => {
            if comptime!(visibility.is_causal()) {
                let capped_window = queries_end.min(comptime!(window.get()));
                seq_q.min(past(s_last + seq_q + capped_window, queries_end))
            } else {
                select(
                    s_last >= past(attended, comptime!(window.get())),
                    seq_q,
                    0usize,
                )
            }
        }
    };
    let q_end = select(in_bounds > 0, q_end_raw, 0usize);
    KeySpan::new(q_first, q_end)
}

/// Tight upper bound on `visible_key_span(...).steps_of_position_count(keys_per_step).step_count`
/// over all query boxes of `region_query_count` queries on a sequence attending `attended` keys.
#[cube]
fn max_visible_key_steps(
    attended: usize,
    #[comptime] region_query_count: usize,
    #[comptime] keys_per_step: usize,
    #[comptime] visibility: AttentionVisibility,
) -> usize {
    let attended_steps = attended.div_ceil(keys_per_step);
    #[comptime]
    let window = visibility.window();
    match window {
        None => attended_steps,
        Some(window) => {
            if comptime!(visibility.is_causal()) {
                let max_span = comptime!(
                    window
                        .get()
                        .saturating_add(region_query_count - 1)
                        .saturating_add(keys_per_step - 1)
                        .div_ceil(keys_per_step)
                );
                attended_steps.min(max_span)
            } else {
                let span = KeySpan::new(past(attended, comptime!(window.get())), attended);
                span.steps_of_position_count(keys_per_step).step_count
            }
        }
    }
}

/// Partition `step_count` local steps starting at `first_global_step` (interleaved by `turn_count`)
/// against `seen_by_all` at step width `region_key_count`.
#[cube]
fn step_split_compute(
    seen_by_all: &KeySpan,
    first_global_step: usize,
    step_count: usize,
    #[comptime] region_key_count: usize,
    #[comptime] turn_count: usize,
    #[comptime] has_leading_mask: bool,
) -> StepSplit {
    let end_unmasked_global = seen_by_all.end / region_key_count;
    let k_end = past(end_unmasked_global, first_global_step)
        .div_ceil(turn_count)
        .min(step_count);
    let k_start = if comptime!(has_leading_mask) {
        let first_unmasked_global = seen_by_all.start.div_ceil(region_key_count);
        past(first_unmasked_global, first_global_step)
            .div_ceil(turn_count)
            .min(step_count)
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
    use core::num::NonZeroUsize;
    use cubecl::TestRuntime;

    #[cube(harness)]
    fn harness_key_span_new(start: u32, end: u32) -> (u32, u32) {
        let span = KeySpan::new(start as usize, end as usize);
        (span.start as u32, span.end as u32)
    }

    #[cube(harness)]
    fn harness_key_span_steps(start: u32, end: u32, #[comptime] step: usize) -> (u32, u32) {
        let range = KeySpan::new(start as usize, end as usize).steps_of_position_count(step);
        (range.first_step as u32, range.step_count as u32)
    }

    #[cube(harness)]
    fn harness_key_span_relative_to(start: u32, end: u32, origin: u32, len: u32) -> (u32, u32) {
        let rel =
            KeySpan::new(start as usize, end as usize).relative_to(origin as usize, len as usize);
        (rel.start as u32, rel.end as u32)
    }

    #[cube(harness)]
    fn harness_visible_key_span(
        attended: u32,
        seq_q: u32,
        queries_end: u32,
        q_origin: u32,
        #[comptime] region_q: usize,
        #[comptime] visibility: AttentionVisibility,
    ) -> (u32, u32) {
        let span = visible_key_span(
            attended as usize,
            seq_q as usize,
            queries_end as usize,
            q_origin as usize,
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
        #[comptime] visibility: AttentionVisibility,
        #[comptime] has_mask: bool,
    ) -> (u32, u32) {
        let span = seen_by_all_key_span(
            attended as usize,
            seq_q as usize,
            queries_end as usize,
            q_origin as usize,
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
        #[comptime] visibility: AttentionVisibility,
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
    fn harness_step_split(
        seen_start: u32,
        seen_end: u32,
        first_global_step: u32,
        step_count: u32,
        #[comptime] region_key_count: usize,
        #[comptime] turn_count: usize,
        #[comptime] has_leading_mask: bool,
    ) -> (u32, u32, u32, u32) {
        let split = step_split_compute(
            &KeySpan::new(seen_start as usize, seen_end as usize),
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
            split.masked_count() as u32,
        )
    }

    #[cube(harness)]
    fn harness_max_visible_key_steps(
        attended: u32,
        #[comptime] region_q: usize,
        #[comptime] keys_per_step: usize,
        #[comptime] visibility: AttentionVisibility,
    ) -> u32 {
        max_visible_key_steps(attended as usize, region_q, keys_per_step, visibility) as u32
    }

    #[test]
    fn key_span_new_normalizes_empty_and_inverted_bounds() {
        assert_eq!(harness_key_span_new::harness::<TestRuntime>(5, 12), (5, 12));
        assert_eq!(harness_key_span_new::harness::<TestRuntime>(7, 7), (0, 0));
        assert_eq!(harness_key_span_new::harness::<TestRuntime>(15, 4), (0, 0));
    }

    #[test]
    fn key_span_steps_covers_empty_aligned_and_unaligned_spans() {
        assert_eq!(
            harness_key_span_steps::harness::<TestRuntime>(0, 0, 16),
            (0, 0)
        );
        assert_eq!(
            harness_key_span_steps::harness::<TestRuntime>(32, 96, 16),
            (2, 4)
        );
        assert_eq!(
            harness_key_span_steps::harness::<TestRuntime>(31, 32, 16),
            (1, 1)
        );
        assert_eq!(
            harness_key_span_steps::harness::<TestRuntime>(19, 53, 16),
            (1, 3)
        );
    }

    #[test]
    fn key_span_relative_to_clips_every_overlap_position() {
        // Wholly before, straddling start, inside, straddling end, covering, wholly past.
        assert_eq!(
            harness_key_span_relative_to::harness::<TestRuntime>(0, 64, 64, 64),
            (0, 0)
        );
        assert_eq!(
            harness_key_span_relative_to::harness::<TestRuntime>(30, 80, 64, 64),
            (0, 16)
        );
        assert_eq!(
            harness_key_span_relative_to::harness::<TestRuntime>(70, 100, 64, 64),
            (6, 36)
        );
        assert_eq!(
            harness_key_span_relative_to::harness::<TestRuntime>(100, 150, 64, 64),
            (36, 64)
        );
        assert_eq!(
            harness_key_span_relative_to::harness::<TestRuntime>(10, 200, 64, 64),
            (0, 64)
        );
        assert_eq!(
            harness_key_span_relative_to::harness::<TestRuntime>(128, 200, 64, 64),
            (0, 0)
        );
    }

    #[test]
    fn visible_key_span_clamps_recent_and_windowed() {
        let recent = AttentionVisibility::Recent {
            window: NonZeroUsize::new(2048).unwrap(),
        };
        assert_eq!(
            harness_visible_key_span::harness::<TestRuntime>(262_144, 8, 262_144, 0, 8, recent),
            (260_096, 262_144)
        );
        assert_eq!(
            harness_visible_key_span::harness::<TestRuntime>(500, 8, 500, 0, 8, recent),
            (0, 500)
        );
        assert_eq!(
            harness_visible_key_span::harness::<TestRuntime>(0, 8, 0, 0, 8, recent),
            (0, 0)
        );

        let windowed_last = AttentionVisibility::Windowed {
            window: NonZeroUsize::new(53).unwrap(),
            queries: QueryPlacement::Last,
        };
        assert_eq!(
            harness_visible_key_span::harness::<TestRuntime>(300, 8, 300, 0, 16, windowed_last),
            (240, 300)
        );

        let windowed_first = AttentionVisibility::Windowed {
            window: NonZeroUsize::new(53).unwrap(),
            queries: QueryPlacement::First,
        };
        // q_origin = 160 -> first visible key = 108 >= attended (100) -> empty.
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
        // Out-of-bounds query box -> empty.
        assert_eq!(
            harness_visible_key_span::harness::<TestRuntime>(300, 8, 300, 8, 16, windowed_last),
            (0, 0)
        );
    }

    #[test]
    fn seen_by_all_key_span_returns_unmasked_interior_and_empty_when_masked() {
        let windowed = AttentionVisibility::Windowed {
            window: NonZeroUsize::new(53).unwrap(),
            queries: QueryPlacement::Last,
        };
        assert_eq!(
            harness_seen_by_all_key_span::harness::<TestRuntime>(
                300, 8, 300, 0, 16, windowed, false
            ),
            (247, 293)
        );
        assert_eq!(
            harness_seen_by_all_key_span::harness::<TestRuntime>(
                300, 8, 300, 0, 16, windowed, true
            ),
            (0, 0)
        );
    }

    #[test]
    fn visible_query_span_clamps_both_ends_for_windowed_and_recent() {
        let windowed = AttentionVisibility::Windowed {
            window: NonZeroUsize::new(53).unwrap(),
            queries: QueryPlacement::Last,
        };
        // Key box [224, 240): last key is 239 -> outside window for every query in 0..8.
        assert_eq!(
            harness_visible_query_span::harness::<TestRuntime>(300, 8, 300, 224, 16, windowed),
            (0, 0)
        );
        // Key box [240, 241): only q = 0 sees key 240.
        assert_eq!(
            harness_visible_query_span::harness::<TestRuntime>(300, 8, 300, 240, 1, windowed),
            (0, 1)
        );
        let recent = AttentionVisibility::Recent {
            window: NonZeroUsize::new(53).unwrap(),
        };
        // Key box [0, 16) is wholly before 300 - 53 = 247 -> empty.
        assert_eq!(
            harness_visible_query_span::harness::<TestRuntime>(300, 8, 300, 0, 16, recent),
            (0, 0)
        );
        // Key box [240, 256) overlaps 247..300 -> all queries 0..8.
        assert_eq!(
            harness_visible_query_span::harness::<TestRuntime>(300, 8, 300, 240, 16, recent),
            (0, 8)
        );
    }

    #[test]
    fn step_range_slice_maps_stream_portion_into_global_window() {
        assert_eq!(
            harness_step_range_slice::harness::<TestRuntime>(100, 10, 3, 4),
            (103, 4)
        );
        assert_eq!(
            harness_step_range_slice::harness::<TestRuntime>(100, 10, 8, 5),
            (108, 2)
        );
        assert_eq!(
            harness_step_range_slice::harness::<TestRuntime>(100, 10, 10, 5),
            (0, 0)
        );
    }

    #[test]
    fn interleaved_turn_partitions_unaligned_window_and_maps_slots_bijectively() {
        for (first_step, step_count, turns) in [
            (0u32, 0u32, 8usize),
            (13, 3, 8),
            (13, 19, 8),
            (10, 4, 7),
            (16_256, 128, 32),
            (16_259, 5, 7),
        ] {
            let mut covered = Vec::new();
            let mut slots = Vec::new();
            for c in 0..turns as u32 {
                let (walk_start, first_global, count, slot, active) =
                    harness_interleaved_turn::harness::<TestRuntime>(
                        first_step, step_count, c, turns,
                    );
                slots.push(slot);
                assert_eq!(active, (step_count as usize).min(turns).max(1) as u32);
                assert_eq!(first_global, c + walk_start * turns as u32);
                if step_count == 0 {
                    assert_eq!((walk_start, count, slot, active), (0, 0, c, 1));
                } else {
                    assert_eq!(count > 0, slot < active);
                    for k in 0..count {
                        covered.push(first_global + k * turns as u32);
                    }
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
    }

    #[test]
    fn step_split_partitions_leading_unmasked_and_trailing_steps() {
        // Windowed interior [247, 293), step size 16 -> unmasked global steps 16..18 (256..288).
        // Single cube starting at global step 15 for 4 steps (15, 16, 17, 18):
        // leading = 1 (step 15), unmasked = 2 (steps 16, 17), trailing = 1 (step 18).
        assert_eq!(
            harness_step_split::harness::<TestRuntime>(247, 293, 15, 4, 16, 1, true),
            (1, 2, 1, 2)
        );

        // Narrow interior [250, 260) has no whole 16-key step -> all trailing, 0 leading, 0 unmasked.
        assert_eq!(
            harness_step_split::harness::<TestRuntime>(250, 260, 15, 2, 16, 1, true),
            (0, 0, 2, 2)
        );

        // Unwindowed causal [0, 293), interleaved cube starting at global step 1 with turn_count = 7,
        // 4 steps (1, 8, 15, 22): unmasked global < 18 -> 3 unmasked (1, 8, 15), 1 trailing (22).
        assert_eq!(
            harness_step_split::harness::<TestRuntime>(0, 293, 1, 4, 16, 7, false),
            (0, 3, 1, 1)
        );
    }

    #[test]
    fn max_visible_key_steps_bounds_every_query_box() {
        let windowed = AttentionVisibility::Windowed {
            window: NonZeroUsize::new(53).unwrap(),
            queries: QueryPlacement::Last,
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
        let recent = AttentionVisibility::Recent {
            window: NonZeroUsize::new(53).unwrap(),
        };
        let bound = harness_max_visible_key_steps::harness::<TestRuntime>(300, 16, 16, recent);
        let (start, end) =
            harness_visible_key_span::harness::<TestRuntime>(300, 64, 300, 0, 16, recent);
        let (_, step_count) = harness_key_span_steps::harness::<TestRuntime>(start, end, 16);
        assert_eq!(step_count, bound);
    }
}
