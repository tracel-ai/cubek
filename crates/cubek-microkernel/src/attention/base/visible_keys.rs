use super::distance_bias::DistanceBias;
use crate::attention::{AttentionVisibility, B, G, Q, QueryPlacement, S};
use cubecl::tile::procedural::{
    MemoryValues, Procedural, Reads, Recipe, RecipeCoords, RecipeExpand,
};
use cubecl::tile::{Dimension, Partitioning, Region, Space, Tile};
use cubecl::{self as cubecl, cube, ir::Scope, prelude::*};

/// Which keys a query sees, and the bias its scores are summed with: at a key it sees, zero or,
/// under a [distance bias](VisibleKeys::with_distance_bias), the table's; the minimum value
/// elsewhere. A microkernel that holds a tile of scores sums the bias into it; one that scores keys
/// in its own registers asks [`sees`](VisibleKeys::sees) and
/// [`seen_bias`](VisibleKeys::seen_bias). A query sees the first `attended` keys; under [`Causal`](AttentionVisibility::Causal) none past its own position: query
/// `q` of `queries` sees key `s` where `s + queries ≤ q + queries_end`; under
/// [`Windowed`](AttentionVisibility::Windowed) none `window` or more before it either, where `s +
/// queries + window > q + queries_end`; under [`Recent`](AttentionVisibility::Recent) the last
/// `window` of them, where `s + window ≥ attended`; and, where there is a mask, none whose cell is
/// not zero.
///
/// A distance is counted back from the query's position: `q + queries_end − queries` under a causal
/// visibility, the last attended key's under any other.
#[derive(CubeType, Clone)]
pub struct VisibleKeys {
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
    #[cube(comptime)]
    visibility: AttentionVisibility,
}

#[cube]
impl VisibleKeys {
    /// Keys attended, a prefix of the buffers' keys: none past it is read.
    pub fn attended(&self) -> u32 {
        self.attended
    }

    /// Queries of the owner's sequence.
    pub fn seq_q(&self) -> u32 {
        self.seq_q
    }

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
        let (first_query, queries) = query_ends
            .clone()
            .map::<(u32, u32), _>(|ends| {
                let (start, end) = VisibleKeys::run_bounds(ends, sequence, queries);
                (start, end - start)
            })
            .unwrap_or((0u32, queries));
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
            owner: ComptimeOption::new_Some(owner.clone()),
            first_query,
            distance_bias: ComptimeOption::new_None(),
            visibility,
        }
    }

    /// The same keys, each seen score summed with the cell of `table`, `[B, KV, G, Q, S]` with the
    /// distance along `S`, at the key's distance before its query, where there is a table.
    ///
    /// # Assumptions
    ///
    /// - `self` comes from [`new`](VisibleKeys::new), which states the box `table` is cut to.
    /// - `table` holds a row for each query, the sequences' rows end to end where
    ///   [`new`](VisibleKeys::new) was given their ends.
    ///
    /// # Guarantees
    ///
    /// A distance at or past the table's extent along `S` adds zero.
    ///
    /// # Panics
    ///
    /// Panics at expansion time for a table over keys stated by
    /// [`of_keys`](VisibleKeys::of_keys).
    #[allow(
        clippy::clone_on_copy,
        reason = "the cube macro expands no dereference of a comptime option, only its clone"
    )]
    pub fn with_distance_bias(&self, table: &ComptimeOption<Tile>) -> VisibleKeys {
        let distance_bias = table.clone().map(|table| {
            let owner = self.owner.clone().unwrap();
            DistanceBias::new(&table, &owner, self.first_query)
        });

        VisibleKeys {
            attended: self.attended,
            seq_q: self.seq_q,
            queries_end: self.queries_end,
            mask: self.mask.clone(),
            owner: self.owner.clone(),
            first_query: self.first_query,
            distance_bias,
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
            owner: ComptimeOption::new_None(),
            first_query: 0u32,
            distance_bias: ComptimeOption::new_None(),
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

    /// The biases a walk over `region`'s keys sums its steps' scores with, over `partitioning`'s
    /// heads, queries and keys ([`StepBias`]): none on a step whose every key every query of
    /// `region` sees and no distance bias weighs, the visibility's on any other.
    ///
    /// # Assumptions
    ///
    /// `partitioning` spans `[G, Q, S]` and `region` spans `Q`.
    ///
    /// # Guarantees
    ///
    /// Sets `unmasked` to `Some` iff neither a window nor a mask hides keys and there is no distance
    /// bias, and sets `seen_by_all` to `0` under a window or a mask.
    ///
    /// # Panics
    ///
    /// Panics at expansion time if `partitioning` does not span `[G, Q, S]`.
    pub fn step_bias<E: Numeric>(&self, partitioning: &Partitioning, region: &Region) -> StepBias {
        StepBias {
            masked: self.bias::<E>(partitioning),
            unmasked: self.unmasked_bias::<E>(partitioning),
            seen_by_all: self.seen_by_all(region),
        }
    }

    /// Keys from the first that every query of `region` sees: the attended keys, under a causal
    /// visibility those before the first query's own position too. None under a window or a mask,
    /// which hide keys a count from the first does not say.
    ///
    /// # Assumptions
    ///
    /// `region` spans `Q`.
    ///
    /// # Guarantees
    ///
    /// Returns `0` when a window or mask is present; otherwise returns at most `self.attended`.
    pub fn seen_by_all(&self, region: &Region) -> usize {
        // Query `q` sees key `s` where `s + queries ≤ q + queries_end`: the region's first query
        // sees below its reach.
        let reach = region.origin(Q) + 1 + self.queries_end as usize;
        let mut seen = self.seen_below(reach);
        let has_unmasked = self.has_unmasked();
        if comptime!(!has_unmasked) {
            seen = 0;
        }
        seen
    }

    /// Steps of `queries_per_step` queries before the first that sees `region`'s first key: what
    /// a walk owned by the keys skips. Under a causal visibility a query sees no key past its own
    /// position, so the queries before `s + queries − queries_end` see none of the region's;
    /// every query may see a key otherwise.
    pub fn first_query_step(&self, region: &Region, #[comptime] queries_per_step: usize) -> usize {
        let mut first = 0usize;
        if comptime!(self.visibility.is_causal()) {
            first = VisibleKeys::past(
                region.origin(S) + self.seq_q as usize,
                self.queries_end as usize,
            );
        }
        first / queries_per_step
    }

    /// Steps of `keys_per_step` keys that the first `region_queries` queries of `region` see: the
    /// steps from `region`'s first key on, every `in_turns`-th of them where that many walkers take
    /// a walk's steps in turns. A step the last visible key falls in is taken whole; the bias masks
    /// its tail. A region that starts past every key its queries see, a cube's run of a split walk,
    /// takes none.
    ///
    /// A window bounds the keys a query sees from below too, and the walk still starts at
    /// `region`'s first key: a step wholly before the window weighs nothing in the softmax, which
    /// keeps a masked slice's zero sum. A mask is read as the steps are, never to count them.
    pub fn steps(
        &self,
        region: &Region,
        #[comptime] region_queries: usize,
        #[comptime] keys_per_step: usize,
        #[comptime] in_turns: usize,
    ) -> usize {
        let visible = self.visible_steps(region, region_queries, keys_per_step);
        VisibleKeys::past(visible, region.origin(S) / keys_per_step).div_ceil(in_turns)
    }

    /// How many of `cubes` cubes taking turns of `keys_per_step` keys have at least one step
    /// that the first `region_queries` queries of `region` see, and at least one so an empty
    /// sequence still writes its zero output through the first cube.
    pub fn active_cubes(
        &self,
        region: &Region,
        #[comptime] region_queries: usize,
        #[comptime] keys_per_step: usize,
        #[comptime] cubes: usize,
    ) -> usize {
        let visible = self.visible_steps(region, region_queries, keys_per_step);
        visible.min(cubes).max(1usize)
    }

    /// Whether query `query` of head `head` in its key head's group sees key `key`.
    pub fn sees(&self, head: u32, query: u32, key: u32) -> bool {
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
impl VisibleKeys {
    /// Whether a distance bias weighs the seen keys.
    pub(crate) fn is_distance_biased(&self) -> comptime_type!(bool) {
        comptime!(self.distance_bias.is_some())
    }

    /// Whether a count from the first key says which keys every query sees: neither a window nor a
    /// mask hides keys. A distance bias hides none, and still leaves no step unmasked.
    fn has_unmasked(&self) -> comptime_type!(bool) {
        comptime!(self.visibility.window().is_none() && self.mask.is_none())
    }

    /// Zero bias tile for unmasked steps when any step can be unmasked, else none.
    fn unmasked_bias<E: Numeric>(&self, partitioning: &Partitioning) -> ComptimeOption<Tile> {
        let has_unmasked = self.has_unmasked();
        // A distance bias leaves no step unbiased, though the keys every query sees stay the same.
        if comptime!(has_unmasked && self.distance_bias.is_none()) {
            ComptimeOption::new_Some(
                Procedural::zero::<E>(comptime!(partitioning.space().subspace(&[G, Q, S])))
                    .tile_in::<E>(partitioning),
            )
        } else {
            ComptimeOption::new_None()
        }
    }

    /// Count of `keys_per_step`-wide key steps visible to the last of the first `region_queries`
    /// queries of `region`.
    fn visible_steps(
        &self,
        region: &Region,
        #[comptime] region_queries: usize,
        #[comptime] keys_per_step: usize,
    ) -> usize {
        // The region's last query sees below its reach.
        let reach = region.origin(Q) + region_queries + self.queries_end as usize;
        self.seen_below(reach).div_ceil(keys_per_step)
    }

    /// Where sequence `sequence`'s run of `ends`, the cumulative counts of `queries` lying end to
    /// end, starts and ends: the end at most `queries`, the start at most the end.
    fn run_bounds(ends: &Tensor<u32>, sequence: usize, queries: u32) -> (u32, u32) {
        let run = VisibleKeys::capped_entry(sequence, ends.shape(0));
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
            VisibleKeys::past(query + queries_end, key + self.seq_q as usize)
        } else {
            VisibleKeys::past(queries_end, key + 1)
        };
        distance as u32
    }

    /// `sequence`, a sequence's entry of a tensor holding `entries`, read as the last past them.
    fn capped_entry(sequence: usize, entries: usize) -> usize {
        sequence.min(entries - 1)
    }

    /// How far `value` lies past `start`: none where it does not.
    fn past(value: usize, start: usize) -> usize {
        value.max(start) - start
    }

    /// Keys from the first that a query reaching `reach` sees, of the attended ones: under a
    /// causal visibility, those below its reach past the queries.
    fn seen_below(&self, reach: usize) -> usize {
        let mut seen = self.attended as usize;
        if comptime!(self.visibility.is_causal()) {
            seen = seen.min(VisibleKeys::past(reach, self.seq_q as usize));
        }
        seen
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
                owner: self.owner.clone(),
                first_query: self.first_query,
                distance_bias: self.distance_bias.clone(),
                visibility: comptime!(self.visibility),
            },
        )
        .tile_in::<E>(partitioning)
    }
}

#[cube]
impl<E: Numeric> Recipe<E> for VisibleKeys {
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

impl Reads for VisibleKeysExpand {
    fn reads(&self, _scope: &Scope, dimension: Dimension) -> bool {
        let cells = self.mask.is_some() || self.distance_bias.is_some();
        dimension == S
            || ((self.visibility.is_causal() || cells) && dimension == Q)
            || (cells && dimension == G)
    }
}

/// The biases of a walk's steps ([`VisibleKeys::step_bias`]): a step that lies within the first
/// `seen_by_all` keys, which every query of the walk's region sees, sums its scores with
/// `unmasked`, zero everywhere, which the softmax takes as no bias ([`Procedural::zero`]): the max
/// over the raw scores, scaled once a row, and each cell's exponential one multiply-add. Any other
/// with `masked`, the visibility's, read at each cell. The unmasked steps of a walk in key order
/// come first ([`unmasked_steps`](Self::unmasked_steps)).
///
/// # Assumptions
///
/// `masked`, and `unmasked` when present, span `[G, Q, S]`.
#[derive(CubeType, Clone)]
pub struct StepBias {
    pub masked: Tile,
    /// Zero bias for steps every query of the walk's region sees whole; absent under a window or a
    /// mask, which hide keys a count from the first does not say, and under a distance bias.
    pub unmasked: ComptimeOption<Tile>,
    pub seen_by_all: usize,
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
    /// Preserves `seen_by_all` and the presence of `unmasked`.
    ///
    /// # Panics
    ///
    /// Panics at expansion time if `region`'s path does not cover the bias tiles' placement depth.
    pub fn at(&self, region: &Region) -> StepBias {
        StepBias {
            masked: self.masked.at(region),
            unmasked: StepBias::window_unmasked(&self.unmasked, region),
            seen_by_all: self.seen_by_all,
        }
    }

    /// Of `steps` steps of `keys` keys taken one every `in_turns` from step `first`, as a cube
    /// sharing its box with `in_turns - 1` others takes them, those every query sees whole: the
    /// steps a walk takes with the unmasked bias. A run's steps rise and only the last of a box
    /// are masked, so they come first.
    ///
    /// # Assumptions
    ///
    /// `keys > 0` and `in_turns > 0`.
    ///
    /// # Guarantees
    ///
    /// Returns `0` when `unmasked` is absent; otherwise returns a count in `0..=steps` whose
    /// leading global steps lie within `0..self.seen_by_all`.
    pub fn unmasked_steps(
        &self,
        first: usize,
        steps: usize,
        #[comptime] keys: usize,
        #[comptime] in_turns: usize,
    ) -> usize {
        if comptime!(self.unmasked.is_none()) {
            return 0usize.runtime();
        }
        let seen = self.seen_by_all / keys;
        let mut unmasked = 0usize;
        if seen > first {
            unmasked = steps.min((seen - first).div_ceil(in_turns));
        }

        unmasked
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
