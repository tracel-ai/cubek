use crate::attention::plane::{
    PlaneShuffleAttentionMicrokernel, StepReads, StepReadsExpand, StepWalk,
};
use crate::attention::{D, G, KeySpan, Q, S, StepRange, VisibleKeys};
use crate::split_keys_merge::fold_sink;
use cubecl::tile::layout::PageEntry;
use cubecl::tile::space::UnitShare;
use cubecl::tile::{Monoid, Region, Tile, Walk};
use cubecl::{self as cubecl, cube, prelude::*};

/// One plane's rows in its units' registers while it walks the keys: each unit's lines of every
/// row's query and unnormalized output, and its team's running max and sum of every row.
///
/// A unit is team `unit / units_per_key` and holds lines `unit % units_per_key + i · units_per_key`
/// of each row, of the query and of the output alike.
#[derive(CubeType)]
pub struct PlaneShuffleAttention<EA: Float, N: Size> {
    query: Array<Vector<EA, N>>,
    sum: Array<Vector<EA, N>>,
    max: Array<EA>,
    total: Array<EA>,
    #[cube(comptime)]
    microkernel: PlaneShuffleAttentionMicrokernel,
    /// Elements of a line, the operands' one width.
    #[cube(comptime)]
    width: usize,
    /// Lines of a row of the query.
    #[cube(comptime)]
    head_lines: usize,
    /// Lines of a row of the output.
    #[cube(comptime)]
    value_lines: usize,
}

#[cube]
impl<EA: Float, N: Size> PlaneShuffleAttention<EA, N> {
    /// Every plane's rows over `walk` before any key: every team's state, the output at zero, and
    /// each plane's rows of `query`, in `E`, in its units' registers, read off the walk's first
    /// step and pre-scaled by `scale * key_scale * LOG2_E` so every score dot-product lands
    /// directly in log2-space. A value is `val_dim` elements.
    ///
    /// # Assumptions
    ///
    /// - `key_scale` is the per-tensor scale of the keys passed to subsequent
    ///   [`PlaneShuffleAttention::step`] calls (invariant across steps).
    /// - `EA` has sufficient dynamic range (such as `f32`) that `query * scale * key_scale * LOG2_E`
    ///   neither overflows nor underflows to subnormals before the dot product.
    ///
    /// # Guarantees
    ///
    /// - Starts every row with empty softmax state and zero output, with each plane's `query` rows
    ///   loaded and pre-scaled in registers (lanes past the head dimension zeroed).
    pub fn open<E: Float>(
        walk: &Walk,
        query: &Tile,
        scale: EA,
        key_scale: f32,
        #[comptime] val_dim: usize,
        #[comptime] microkernel: PlaneShuffleAttentionMicrokernel,
    ) -> Self {
        let score_scale = scale * EA::cast_from(key_scale) * EA::new(core::f64::consts::LOG2_E);
        let width = query.vector_size();
        let head_lines = comptime!(query.space().extent(D) / width);
        let value_lines = comptime!(val_dim / width);
        let rows = microkernel.seq_q();
        let units_per_key = microkernel.units_per_key();
        let per_head = head_lines.div_ceil(units_per_key);
        let per_value = value_lines.div_ceil(units_per_key);

        let mut sum = Array::<Vector<EA, N>>::new(rows * per_value);
        let mut max = Array::<EA>::new(rows);
        let mut total = Array::<EA>::new(rows);
        #[unroll]
        for r in 0..rows {
            #[unroll]
            for p in 0..per_value {
                sum[r * per_value + p] = Vector::cast_from(0u32);
            }

            max[r] = EA::min_value();
            total[r] = EA::from_int(0);
        }

        let mut shuffle = PlaneShuffleAttention::<EA, N> {
            query: Array::<Vector<EA, N>>::new(rows * per_head),
            sum,
            max,
            total,
            microkernel,
            width,
            head_lines,
            value_lines,
        };

        for plane in walk.planes() {
            shuffle.load_query::<E>(&query.at(&plane), score_scale);
        }

        shuffle
    }

    /// Each team loads its keys of the step from `keys` and `values` ([`StepReads`]), every load
    /// issued before any is used; sums each key's partial dots against each pre-scaled query row;
    /// updates each row's log2-space max and sum once; and adds the values weighted by their
    /// softmax weights times `values.per_tensor_scale()` into the running output. `plane` is its
    /// region of one step of the walk.
    ///
    /// # Assumptions
    ///
    /// - `keys.per_tensor_scale()` was already passed as `key_scale` to
    ///   [`PlaneShuffleAttention::open`].
    /// - When `!checked`, every key in `plane` is `< visible.attended()`, in bounds of `keys` and
    ///   `values`, and visible (`visible.sees(...) == true`) to every query row of the plane.
    ///
    /// # Guarantees
    ///
    /// - When `checked`, keys not seen by a query row contribute zero weight and do not affect
    ///   that row's running max or sum.
    /// - Every seen score takes its distance bias.
    /// - Applies `values.per_tensor_scale()` to every weighted value accumulation without scaling
    ///   each row's running maximum or softmax denominator.
    pub fn step<K: StepReads<N>, L: StepReads<N>>(
        &mut self,
        plane: &Region,
        keys: &K,
        values: &L,
        visible: &VisibleKeys,
        #[comptime] checked: bool,
    ) {
        let microkernel = comptime!(self.microkernel);
        let (head_lines, value_lines) = comptime!((self.head_lines, self.value_lines));
        let rows = microkernel.seq_q();
        let teams = microkernel.teams();
        let in_flight = microkernel.keys_in_flight();
        let units_per_key = microkernel.units_per_key();
        let per_head = head_lines.div_ceil(units_per_key);
        let per_value = value_lines.div_ceil(units_per_key);

        let unit = UNIT_POS_PLANE as usize;
        let (team, lane) = (unit / units_per_key, unit % units_per_key);
        let (first_query, first_key) = (plane.origin(Q), plane.origin(S));
        let head = plane.origin(G) as u32;

        let walk = StepWalk {
            team,
            lane,
            attended: visible.attended(),
            teams,
            keys_in_flight: in_flight,
            units_per_key,
        };

        let key_reads = keys.load(plane, &walk, head_lines, checked);
        let value_reads = values.load(plane, &walk, value_lines, checked);
        let value_scale = EA::cast_from(values.per_tensor_scale());

        // The scores of the step's keys against each row, taken into the row's running max and
        // sum: a key's dot is each unit's lines summed in its team.
        let team_share = comptime!(UnitShare::Group {
            unit_bits: units_per_key - 1
        });
        let width = comptime!(self.width);
        let size!(W1) = 1usize;

        let mut weights = Array::<EA>::new(rows * in_flight);
        let mut corrections = Array::<EA>::new(rows);
        #[unroll]
        for r in 0..rows {
            let query = (first_query + r) as u32;
            let mut scores = Array::<EA>::new(in_flight);
            #[unroll]
            for c in 0..in_flight {
                let mut partial = EA::from_int(0);
                #[unroll]
                for p in 0..per_head {
                    partial += Monoid::reduce::<EA, N>(
                        self.query[r * per_head + p]
                            * Vector::cast_from(key_reads[c * per_head + p]),
                        width,
                        Monoid::Sum,
                    );
                }

                scores[c] = team_share
                    .reduce::<Vector<EA, W1>>(Vector::cast_from(partial), Monoid::Sum)
                    .extract(0usize);
            }

            let biased = visible.is_distance_biased();
            if comptime!(biased) {
                add_distance_bias::<EA>(
                    &mut scores,
                    visible,
                    head,
                    query,
                    first_key + team,
                    teams,
                    in_flight,
                );
            }

            let before = self.max[r];
            let mut after = before;
            #[unroll]
            for c in 0..in_flight {
                let key = (first_key + c * teams + team) as u32;
                after = step_max::<EA>(after, scores[c], visible, head, query, key, checked);
            }

            let mut added = EA::from_int(0);
            #[unroll]
            for c in 0..in_flight {
                let key = (first_key + c * teams + team) as u32;
                let weight =
                    step_weight::<EA>(scores[c], after, visible, head, query, key, checked);
                weights[r * in_flight + c] = weight * value_scale;
                added += weight;
            }

            let correction = (before - after).exp2();
            self.max[r] = after;
            self.total[r] = self.total[r] * correction + added;
            corrections[r] = correction;
        }

        // The values the step's keys weigh, added into each row's lines of the output.
        #[unroll]
        for r in 0..rows {
            #[unroll]
            for p in 0..per_value {
                let mut line = self.sum[r * per_value + p] * Vector::cast_from(corrections[r]);
                #[unroll]
                for c in 0..in_flight {
                    line += Vector::<EA, N>::cast_from(value_reads[c * per_value + p])
                        * Vector::cast_from(weights[r * in_flight + c]);
                }

                self.sum[r * per_value + p] = line;
            }
        }
    }

    /// The teams merged (`close`), then each plane's rows of `region` divided and written into
    /// `out`, `region`'s window of the output, in `E`. Planes that split the same rows' keys are
    /// never stored this way: their walker merges them from what each leaves in slots
    /// (`store_partial`). Where there are `sinks`, `region`'s window of one logit a row with no
    /// value, each row takes it in once before it is divided, and the logsumexp read after counts
    /// it.
    pub fn store_normalized<E: Float>(
        &mut self,
        region: &Region,
        out: &Tile,
        sinks: &ComptimeOption<Tile>,
    ) {
        self.close();
        for plane in region.planes() {
            #[comptime]
            match sinks {
                ComptimeOption::Some(sinks) => self.fold_sinks(&sinks.at(&plane)),
                ComptimeOption::None => {}
            }
            self.store_rows::<E>(&mut out.at(&plane));
        }
    }

    /// Each row's logsumexp, from its max and total, which `store_normalized` merged across the
    /// plane's teams, written into `logsumexp`, `region`'s window of it, by the plane's first unit.
    pub fn store_logsumexp(&self, region: &Region, logsumexp: &Tile) {
        let rows = comptime!(self.microkernel.seq_q());
        let mut values = Array::<EA>::new(rows);
        #[unroll]
        for r in 0..rows {
            let live = self.total[r] > EA::from_int(0);
            values[r] = select(live, self.max[r] + self.total[r].ln(), EA::min_value());
        }

        for plane in region.planes() {
            logsumexp.at(&plane).set_cells(&values, rows);
        }
    }

    /// The teams merged, then each plane's rows of `region` written normalized into `out` in `E`
    /// ([`store_normalized`](Self::store_normalized)), and each row's logsumexp into `logsumexp`
    /// where the caller asks for it ([`store_logsumexp`](Self::store_logsumexp)).
    pub fn store<E: Float>(
        &mut self,
        region: &Region,
        out: &Tile,
        logsumexp: &ComptimeOption<Tile>,
        sinks: &ComptimeOption<Tile>,
    ) {
        self.store_normalized::<E>(region, out, sinks);

        #[comptime]
        match logsumexp {
            ComptimeOption::Some(logsumexp) => self.store_logsumexp(region, logsumexp),
            ComptimeOption::None => {}
        }
    }

    /// The plane's own rows left undivided in slots, the first `rows` of them: row `r`'s output,
    /// running max and running sum at slot `first_slot + r · row_stride` of `slot_out`,
    /// `slot_max` and `slot_sum`, once the teams are merged (`close`).
    #[allow(clippy::too_many_arguments)]
    pub fn store_partial(
        &mut self,
        _walk: &Walk,
        _plane: &Region,
        slot_out: &mut [Vector<EA, N>],
        slot_max: &mut [EA],
        slot_sum: &mut [EA],
        first_slot: usize,
        row_stride: usize,
        rows: usize,
    ) {
        self.close();
        self.write_partial(slot_out, slot_max, slot_sum, first_slot, row_stride, rows);
    }
}

#[cube]
impl<EA: Float, N: Size> PlaneShuffleAttention<EA, N> {
    /// The plane's rows of `query`, windowed to them, each unit loading its lines of every row,
    /// pre-scaled by `score_scale` so every score dot-product lands directly in log2-space.
    fn load_query<E: Float>(&mut self, query: &Tile, score_scale: EA) {
        let microkernel = comptime!(self.microkernel);
        let head_lines = comptime!(self.head_lines);
        let units_per_key = microkernel.units_per_key();
        let per_head = head_lines.div_ceil(units_per_key);

        let lane = UNIT_POS_PLANE as usize % units_per_key;
        let read = query.flat::<E, N>();
        let scale_vec = Vector::<EA, N>::cast_from(score_scale);

        #[unroll]
        for r in 0..microkernel.seq_q() {
            #[unroll]
            for p in 0..per_head {
                let line = lane + p * units_per_key;
                let mut held = Vector::<EA, N>::cast_from(0u32);
                if line < head_lines {
                    held = Vector::<EA, N>::cast_from(read.read(r * head_lines + line)) * scale_vec;
                }

                self.query[r * per_head + p] = held;
            }
        }
    }

    /// The plane's teams merged into one state of its rows: every unit leaves holding the plane's
    /// max and sum of each row, and its lines of the output summed over the teams, each team's
    /// rescaled to the merged max. Run once, after the last step.
    fn close(&mut self) {
        let microkernel = comptime!(self.microkernel);
        let rows = microkernel.seq_q();
        if microkernel.teams() > 1 {
            let units_per_key = microkernel.units_per_key();
            let per_value = comptime!(self.value_lines.div_ceil(units_per_key));
            let teams = comptime!(UnitShare::Group {
                unit_bits: (microkernel.units() - 1) & !(units_per_key - 1)
            });
            let size!(W1) = 1usize;

            #[unroll]
            for r in 0..rows {
                let own = self.max[r];
                let merged = teams
                    .reduce::<Vector<EA, W1>>(Vector::cast_from(own), Monoid::Max)
                    .extract(0usize);
                let weight = (own - merged).exp2();

                self.total[r] = teams
                    .reduce::<Vector<EA, W1>>(
                        Vector::cast_from(self.total[r] * weight),
                        Monoid::Sum,
                    )
                    .extract(0usize);
                self.max[r] = merged;

                #[unroll]
                for p in 0..per_value {
                    self.sum[r * per_value + p] = teams.reduce::<Vector<EA, N>>(
                        self.sum[r * per_value + p] * Vector::cast_from(weight),
                        Monoid::Sum,
                    );
                }
            }
        }

        // The walk kept scores and running maxima scaled by `LOG2_E` so every softmax step uses
        // hardware `exp2`; restore natural-log maxima once before storing logsumexp or partials.
        let ln_2 = EA::new(core::f64::consts::LN_2);
        #[unroll]
        for r in 0..rows {
            let live = self.total[r] > EA::from_int(0);
            self.max[r] = select(live, self.max[r] * ln_2, EA::min_value());
        }
    }

    /// Takes in each closed row's logit in `sinks`, one a row ([`fold_sink`]), scaling its output
    /// by the fold's factor.
    fn fold_sinks(&mut self, sinks: &Tile) {
        let microkernel = comptime!(self.microkernel);
        let rows = microkernel.seq_q();
        let units_per_key = microkernel.units_per_key();
        let per_value = comptime!(self.value_lines.div_ceil(units_per_key));
        let logits = sinks.cells::<EA>(rows);

        #[unroll]
        for r in 0..rows {
            let folded = fold_sink::<EA>(self.max[r], self.total[r], logits[r]);
            self.total[r] = folded.total;
            self.max[r] = folded.max;

            #[unroll]
            for p in 0..per_value {
                self.sum[r * per_value + p] *= Vector::cast_from(folded.factor);
            }
        }
    }

    /// The closed rows written as a partial, the first `rows` of them: row `r`'s running max and
    /// sum at `first_slot + r · row_stride` of `max` and `sum`, and its unnormalized output's line
    /// `l` at that slot times the lines of a value, plus `l`, of `out`
    /// ([`SlotBox`](crate::split_keys_merge::SlotBox)). The first team's units write their
    /// lines, and the plane's first unit the state.
    fn write_partial(
        &self,
        out: &mut [Vector<EA, N>],
        max: &mut [EA],
        sum: &mut [EA],
        first_slot: usize,
        row_stride: usize,
        rows: usize,
    ) {
        let microkernel = comptime!(self.microkernel);
        let value_lines = comptime!(self.value_lines);
        let units_per_key = microkernel.units_per_key();
        let per_value = value_lines.div_ceil(units_per_key);

        let unit = UNIT_POS_PLANE as usize;

        #[unroll]
        for r in 0..microkernel.seq_q() {
            if r < rows {
                let slot = first_slot + r * row_stride;
                if unit < units_per_key {
                    #[unroll]
                    for p in 0..per_value {
                        let line = unit + p * units_per_key;
                        if line < value_lines {
                            out[slot * value_lines + line] = self.sum[r * per_value + p];
                        }
                    }
                }

                if unit == 0 {
                    max[slot] = self.max[r];
                    sum[slot] = self.total[r];
                }
            }
        }
    }

    /// The closed rows normalized and written into `out`, windowed to them: the first team's
    /// units write their lines of each row, divided by the row's sum, and a row that saw no key
    /// writes zeros.
    fn store_rows<E: Float>(&self, out: &mut Tile) {
        let microkernel = comptime!(self.microkernel);
        let value_lines = comptime!(self.value_lines);
        let units_per_key = microkernel.units_per_key();
        let per_value = value_lines.div_ceil(units_per_key);

        let unit = UNIT_POS_PLANE as usize;
        let mut lines = out.flat_mut::<E, N>();

        if unit < units_per_key {
            #[unroll]
            for r in 0..microkernel.seq_q() {
                let total = self.total[r];
                let recip = select(
                    total > EA::from_int(0),
                    EA::from_int(1) / total,
                    EA::from_int(0),
                );

                #[unroll]
                for p in 0..per_value {
                    let line = unit + p * units_per_key;
                    if line < value_lines {
                        lines.write(
                            r * value_lines + line,
                            Vector::cast_from(
                                self.sum[r * per_value + p] * Vector::cast_from(recip),
                            ),
                        );
                    }
                }
            }
        }
    }
}

/// Each of `scores`, of the keys `first`, `first + teams` and on, summed with its distance bias,
/// whose natural units are scaled to the scores' log2 ones.
#[cube]
fn add_distance_bias<EA: Float>(
    scores: &mut Array<EA>,
    visible: &VisibleKeys,
    head: u32,
    query: u32,
    first: usize,
    #[comptime] teams: usize,
    #[comptime] in_flight: usize,
) {
    let log2_e = EA::new(core::f64::consts::LOG2_E);
    #[unroll]
    for c in 0..in_flight {
        let key = (first + c * teams) as u32;
        scores[c] += visible.seen_bias::<EA>(head, query, key) * log2_e;
    }
}

/// Update `after` with `score` if `key` is visible to `(head, query)` (or unconditionally on the
/// unchecked hot path).
#[cube]
fn step_max<EA: Float>(
    after: EA,
    score: EA,
    visible: &VisibleKeys,
    head: u32,
    query: u32,
    key: u32,
    #[comptime] checked: bool,
) -> EA {
    if checked {
        select(visible.sees(head, query, key), max(after, score), after)
    } else {
        // Hot path: caller's `!checked` assumption guarantees `visible.sees(head, query, key)`.
        max(after, score)
    }
}

/// Softmax weight `2^(score - after)` if `key` is visible to `(head, query)` (or unconditionally
/// on the unchecked hot path).
#[cube]
fn step_weight<EA: Float>(
    score: EA,
    after: EA,
    visible: &VisibleKeys,
    head: u32,
    query: u32,
    key: u32,
    #[comptime] checked: bool,
) -> EA {
    if checked {
        select(
            visible.sees(head, query, key),
            (score - after).exp2(),
            EA::from_int(0),
        )
    } else {
        // Hot path: caller's `!checked` assumption guarantees `visible.sees(head, query, key)`.
        (score - after).exp2()
    }
}

/// Whether every key in `[region.origin(S), region.origin(S) + len)` lies inside `seen_by_all`
/// and `visible` admits unmasked steps of `step_width` keys.
///
/// Assumes `region` spans `S`, `step_width > 0`, `len > 0`, and
/// `region.origin(S) + len <= usize::MAX`.
#[cube]
fn is_region_unmasked(
    visible: &VisibleKeys,
    seen_by_all: &KeySpan,
    region: &Region,
    len: usize,
    #[comptime] step_width: usize,
) -> bool {
    let has_unmasked = visible.has_unmasked_step_of_key_count(step_width);
    if comptime!(has_unmasked) {
        seen_by_all.contains_range(region.origin(S), len)
    } else {
        false.runtime()
    }
}

/// In-page step range covering keys of `page` inside `visible_keys`.
///
/// Assumes `page` spans `S`, `keys > 0`, and `page_len + (keys - 1) <= usize::MAX`.
#[cube]
fn page_visible_steps(
    visible_keys: &KeySpan,
    page: &Region,
    page_len: usize,
    #[comptime] keys: usize,
) -> StepRange {
    visible_keys
        .relative_to(page.origin(S), page_len)
        .steps_of_position_count(keys)
}

/// Walk every page of `walk`, cutting each page's keys and values once.
#[cube]
pub fn walk_pages<EA: Float, N: Size, K: StepReads<N>, L: StepReads<N>>(
    planes: &mut PlaneShuffleAttention<EA, N>,
    walk: &Walk,
    key: &K,
    value: &L,
    visible: &VisibleKeys,
    seen_by_all: &KeySpan,
    #[comptime] rows: usize,
    #[comptime] keys: usize,
    #[comptime] page_keys: usize,
) {
    let visible_keys = visible.visible_keys(&walk.region(0), rows);
    for p in 0..walk.total() {
        let page = walk.region(p);
        let (page_keys_tile, page_values) = (key.at(&page), value.at(&page));
        step_page::<EA, N, K, L>(
            planes,
            &page,
            &page_keys_tile,
            &page_values,
            visible,
            &visible_keys,
            seen_by_all,
            keys,
            page_keys,
        );
    }
}

/// Walk all visible steps inside `page`, skipping per-key bounds and visibility checks when the
/// entire page lies within `seen_by_all`.
#[cube]
fn step_page<EA: Float, N: Size, K: StepReads<N>, L: StepReads<N>>(
    planes: &mut PlaneShuffleAttention<EA, N>,
    page: &Region,
    page_keys: &K,
    page_values: &L,
    visible: &VisibleKeys,
    visible_keys: &KeySpan,
    seen_by_all: &KeySpan,
    #[comptime] keys: usize,
    #[comptime] page_key_count: usize,
) {
    let in_page = page.walk();
    let page_len = in_page.total() * keys;

    if is_region_unmasked(visible, seen_by_all, page, page_len, page_key_count) {
        step_in_page::<EA, N, K, L>(
            planes,
            &in_page,
            page_keys,
            page_values,
            visible,
            StepRange {
                first_step: 0usize.runtime(),
                step_count: in_page.total(),
            },
            false,
        );
    } else {
        step_in_page::<EA, N, K, L>(
            planes,
            &in_page,
            page_keys,
            page_values,
            visible,
            page_visible_steps(visible_keys, page, page_len, keys),
            true,
        );
    }
}

/// Execute `steps` of `in_page` with `checked` bounds/visibility handling.
#[cube]
fn step_in_page<EA: Float, N: Size, K: StepReads<N>, L: StepReads<N>>(
    planes: &mut PlaneShuffleAttention<EA, N>,
    in_page: &Walk,
    page_keys: &K,
    page_values: &L,
    visible: &VisibleKeys,
    steps: StepRange,
    #[comptime] checked: bool,
) {
    for i in steps.first_step..steps.first_step + steps.step_count {
        step_region::<EA, N, K, L>(
            planes,
            &in_page.region(i),
            page_keys,
            page_values,
            visible,
            checked,
        );
    }
}

/// Every step of `walk` run by `planes`, each cut with the page table entry read during the step
/// before it, so the table load overlaps that step's compute. Keys and values read one page
/// table, so the key's entry serves both.
#[cube]
pub fn walk_reading_ahead<EA: Float, N: Size, K: StepReads<N>, L: StepReads<N>>(
    planes: &mut PlaneShuffleAttention<EA, N>,
    walk: &Walk,
    key: &K,
    value: &L,
    visible: &VisibleKeys,
    seen_by_all: &KeySpan,
    #[comptime] step_keys: usize,
) {
    let count = walk.total();
    if count > 0 {
        walk_reading_ahead_nonempty::<EA, N, K, L>(
            planes,
            walk,
            count,
            key,
            value,
            visible,
            seen_by_all,
            step_keys,
        );
    }
}

/// `walk_reading_ahead` for `count > 0`.
#[cube]
fn walk_reading_ahead_nonempty<EA: Float, N: Size, K: StepReads<N>, L: StepReads<N>>(
    planes: &mut PlaneShuffleAttention<EA, N>,
    walk: &Walk,
    count: usize,
    key: &K,
    value: &L,
    visible: &VisibleKeys,
    seen_by_all: &KeySpan,
    #[comptime] step_keys: usize,
) {
    let last = count - 1;
    let mut entry = plane_page_entry::<N, K>(walk, key, 0);

    for i in 0..count {
        let next = plane_page_entry::<N, K>(walk, key, (i + 1).min(last));
        let (keys, values) = (key.with_page_entry(&entry), value.with_page_entry(&entry));
        let step = walk.region(i);
        walk_step::<EA, N, K, L>(
            planes,
            &step,
            &keys,
            &values,
            visible,
            seen_by_all,
            step_keys,
        );
        entry = next;
    }
}

/// Execute one step of `walk_reading_ahead`, unchecked when all keys of `step` lie within
/// `seen_by_all`.
#[cube]
fn walk_step<EA: Float, N: Size, K: StepReads<N>, L: StepReads<N>>(
    planes: &mut PlaneShuffleAttention<EA, N>,
    step: &Region,
    keys: &K,
    values: &L,
    visible: &VisibleKeys,
    seen_by_all: &KeySpan,
    #[comptime] step_keys: usize,
) {
    if is_region_unmasked(visible, seen_by_all, step, step_keys, step_keys) {
        step_region::<EA, N, K, L>(planes, step, keys, values, visible, false);
    } else {
        step_region::<EA, N, K, L>(planes, step, keys, values, visible, true);
    }
}

/// Advance `planes` across every plane region of `step`.
#[cube]
fn step_region<EA: Float, N: Size, K: StepReads<N>, L: StepReads<N>>(
    planes: &mut PlaneShuffleAttention<EA, N>,
    step: &Region,
    keys: &K,
    values: &L,
    visible: &VisibleKeys,
    #[comptime] checked: bool,
) {
    for plane in step {
        planes.step::<K, L>(&plane, keys, values, visible, checked);
    }
}

/// The entry `key` is cut with at step `index` of `walk`, for the plane this worker runs there.
#[cube]
fn plane_page_entry<N: Size, K: StepReads<N>>(walk: &Walk, key: &K, index: usize) -> PageEntry {
    let mut entry = PageEntry::unlisted();
    for plane in walk.region(index) {
        entry = key.read_page_entry(&plane);
    }

    entry
}
