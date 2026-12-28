use crate::codebook::{
    CodebookStepReader, CodebookStepReaderExpand, HeldRows, LineDeal, StepWalk, dealt_line,
};
use crate::dual_contract::plane::PlaneShuffleDualContractMicrokernel;
use crate::dual_contract::{D, G, Q, S, StepRange, StepSpan, VisibleSteps};
use cubecl::tile::layout::PageEntry;
use cubecl::tile::space::UnitShare;
use cubecl::tile::{Monoid, Region, Tile, Walk};
use cubecl::{self as cubecl, cube, prelude::*};

/// One plane's rows in its units' registers while it walks the keys: each unit's lines of every
/// row's query and unnormalized output, and its team's running max and sum of every row.
///
/// A unit is team `unit / units_per_key` and holds the lines of each row that its operand deals it
/// ([`LineDeal`]): of the query as the keys', of the output as the values'.
#[derive(CubeType)]
pub struct PlaneShuffleDualContract<EA: Float, N: Size> {
    query: Array<Vector<EA, N>>,
    sum: Array<Vector<EA, N>>,
    max: Array<EA>,
    total: Array<EA>,
    #[cube(comptime)]
    microkernel: PlaneShuffleDualContractMicrokernel,
    #[cube(comptime)]
    query_rows: DealtRow,
    #[cube(comptime)]
    output_rows: DealtRow,
}

/// A row's lines, dealt to the units of a team.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct DealtRow {
    line_count: usize,
    deal: LineDeal,
    units_per_key: usize,
}

impl DealtRow {
    fn lines_per_unit(self) -> usize {
        self.deal
            .lines_per_unit(self.line_count, self.units_per_key)
    }

    /// `rows` rows like this one as a unit of `microkernel` meets its keys with them.
    fn held(self, rows: usize, microkernel: PlaneShuffleDualContractMicrokernel) -> HeldRows {
        HeldRows {
            row_count: rows,
            steps_in_flight_count: microkernel.keys_in_flight(),
            lines_per_unit: self.lines_per_unit(),
        }
    }
}

#[cube]
impl<EA: Float, N: Size> PlaneShuffleDualContract<EA, N> {
    /// Every plane's rows over `walk` before any key: every team's state, the output at zero, and
    /// each plane's rows of `query`, in `E`, in its units' registers, read off the walk's first
    /// step and pre-scaled by `scale`, the keys' per-tensor scale and `LOG2_E` so every score
    /// dot-product lands directly in log2-space. A value is `val_dim` elements.
    ///
    /// # Assumptions
    ///
    /// - `keys` and `values` are the ones passed to subsequent [`PlaneShuffleDualContract::step`]
    ///   calls, or windows of them.
    /// - `EA` has sufficient dynamic range (such as `f32`) that the pre-scaled query neither
    ///   overflows nor underflows to subnormals before the dot product.
    ///
    /// # Guarantees
    ///
    /// - Starts every row with empty softmax state and zero output, with each plane's `query` rows
    ///   loaded and pre-scaled in registers (lanes past the head dimension zeroed).
    pub fn open<E: Float, K: CodebookStepReader<N>, L: CodebookStepReader<N>>(
        walk: &Walk,
        query: &Tile,
        keys: &K,
        values: &L,
        scale: EA,
        #[comptime] val_dim: usize,
        #[comptime] microkernel: PlaneShuffleDualContractMicrokernel,
    ) -> Self {
        let score_scale =
            scale * EA::cast_from(keys.per_tensor_scale()) * EA::new(core::f64::consts::LOG2_E);
        let width = query.vector_size();
        let (key_deal, value_deal) = (keys.deal(), values.deal());
        let units_per_key = microkernel.units_per_key();
        let query_rows = comptime!(DealtRow {
            line_count: query.space().extent(D) / width,
            deal: key_deal,
            units_per_key,
        });
        let output_rows = comptime!(DealtRow {
            line_count: val_dim / width,
            deal: value_deal,
            units_per_key,
        });
        let rows = microkernel.seq_q();
        let per_head = query_rows.lines_per_unit();
        let per_value = output_rows.lines_per_unit();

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

        let mut shuffle = PlaneShuffleDualContract::<EA, N> {
            query: Array::<Vector<EA, N>>::new(rows * per_head),
            sum,
            max,
            total,
            microkernel,
            query_rows,
            output_rows,
        };

        for plane in walk.planes() {
            shuffle.load_query::<E>(&query.at(&plane), score_scale);
        }

        shuffle
    }

    /// Each team loads its keys of the step from `keys` and `values` ([`CodebookStepReader`]), every load
    /// issued before any is used; sums each key's partial dots against each pre-scaled query row;
    /// updates each row's log2-space max and sum once; and adds the values weighted by their
    /// softmax weights times `values.per_tensor_scale()` into the running output. `plane` is its
    /// region of one step of the walk.
    ///
    /// # Assumptions
    ///
    /// - [`PlaneShuffleDualContract::open`] took `keys` and `values`, or what they are windows of.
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
    pub fn step<K: CodebookStepReader<N>, L: CodebookStepReader<N>>(
        &mut self,
        plane: &Region,
        keys: &K,
        values: &L,
        visible: &VisibleSteps,
        #[comptime] checked: bool,
    ) {
        let microkernel = comptime!(self.microkernel);
        let (query_rows, output_rows) = comptime!((self.query_rows, self.output_rows));
        let rows = microkernel.seq_q();
        let teams = microkernel.teams();
        let in_flight = microkernel.keys_in_flight();
        let units_per_key = microkernel.units_per_key();

        let unit = UNIT_POS_PLANE as usize;
        let (team, lane) = (unit / units_per_key, unit % units_per_key);
        let (first_query, first_key) = (plane.origin(Q), plane.origin(S));
        let head = plane.origin(G) as u32;

        let walk = StepWalk {
            team,
            lane,
            active_step_count: visible.attended(),
            team_count: teams,
            steps_in_flight_count: in_flight,
            units_per_step_count: units_per_key,
            step_dim: S,
        };

        let key_reads = keys.read_step(plane, &walk, query_rows.line_count, checked);
        let value_reads = values.read_step(plane, &walk, output_rows.line_count, checked);
        let value_scale = EA::cast_from(values.per_tensor_scale());

        let team_share = comptime!(UnitShare::Group {
            unit_bits: units_per_key - 1
        });
        let size!(W1) = 1usize;

        let mut weights = Array::<EA>::new(rows * in_flight);
        let mut corrections = Array::<EA>::new(rows);
        // The scores of the step's keys against each row, taken into the row's running max and
        // sum: a key's dot is each unit's lines summed in its team.
        let together = keys.rows_met_together(rows);
        #[unroll]
        for met in 0..comptime!(rows / together) {
            let first_row = comptime!(met * together);
            let partial_dots = keys.partial_dots::<EA>(
                &key_reads,
                &self.query,
                first_row,
                comptime!(query_rows.held(together, microkernel)),
            );
            #[unroll]
            for t in 0..comptime!(together) {
                let r = comptime!(first_row + t);
                let query = (first_query + r) as u32;
                let mut scores = Array::<EA>::new(in_flight);
                #[unroll]
                for c in 0..in_flight {
                    let partial = Vector::cast_from(partial_dots[t * in_flight + c]);
                    scores[c] = team_share
                        .reduce::<Vector<EA, W1>>(partial, Monoid::Sum)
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
        }

        values.add_weighted::<EA>(
            &value_reads,
            &weights,
            &corrections,
            &mut self.sum,
            comptime!(output_rows.held(rows, microkernel)),
        );
    }

    /// The teams merged (`close`), then each plane's rows of `region` divided and written into
    /// `out`, `region`'s window of the output, in `E`. Planes that split the same rows' keys are
    /// never stored this way: their walker merges them from what each leaves in slots
    /// (`store_partial`).
    pub fn store_normalized<E: Float>(&mut self, region: &Region, out: &Tile) {
        self.close();
        for plane in region.planes() {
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
    ) {
        self.store_normalized::<E>(region, out);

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
impl<EA: Float, N: Size> PlaneShuffleDualContract<EA, N> {
    /// The plane's rows of `query`, windowed to them, each unit loading its lines of every row,
    /// pre-scaled by `score_scale` so every score dot-product lands directly in log2-space.
    fn load_query<E: Float>(&mut self, query: &Tile, score_scale: EA) {
        let microkernel = comptime!(self.microkernel);
        let query_rows = comptime!(self.query_rows);
        let head_lines = comptime!(query_rows.line_count);
        let per_head = query_rows.lines_per_unit();

        let lane = UNIT_POS_PLANE as usize % microkernel.units_per_key();
        let read = query.flat::<E, N>();
        let scale_vec = Vector::<EA, N>::cast_from(score_scale);

        #[unroll]
        for r in 0..microkernel.seq_q() {
            #[unroll]
            for p in 0..per_head {
                let line = held_line_of_row(lane, p, query_rows);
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
            let per_value = comptime!(self.output_rows.lines_per_unit());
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

    /// The closed rows written as a partial, the first `rows` of them: row `r`'s running max and
    /// sum at `first_slot + r · row_stride` of `max` and `sum`, and its unnormalized output's line
    /// `l` at that slot times the lines of a value, plus `l`, of `out`
    /// ([`SplitStateBox`](crate::online_softmax_merge::SplitStateBox)). The first team's units write their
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
        let output_rows = comptime!(self.output_rows);
        let value_lines = comptime!(output_rows.line_count);
        let units_per_key = microkernel.units_per_key();
        let per_value = output_rows.lines_per_unit();

        let unit = UNIT_POS_PLANE as usize;

        #[unroll]
        for r in 0..microkernel.seq_q() {
            if r < rows {
                let slot = first_slot + r * row_stride;
                if unit < units_per_key {
                    #[unroll]
                    for p in 0..per_value {
                        let line = held_line_of_row(unit, p, output_rows);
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
        let output_rows = comptime!(self.output_rows);
        let value_lines = comptime!(output_rows.line_count);
        let units_per_key = microkernel.units_per_key();
        let per_value = output_rows.lines_per_unit();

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
                    let line = held_line_of_row(unit, p, output_rows);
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

/// The line of `row` that unit `lane` of its team holds in `slot`, past the row's lines where it
/// holds none.
#[cube]
fn held_line_of_row(lane: usize, #[comptime] slot: usize, #[comptime] row: DealtRow) -> usize {
    dealt_line(lane, slot, row.deal, row.line_count, row.units_per_key)
}

/// Each of `scores`, of the keys `first`, `first + teams` and on, summed with its distance bias,
/// whose natural units are scaled to the scores' log2 ones.
#[cube]
fn add_distance_bias<EA: Float>(
    scores: &mut Array<EA>,
    visible: &VisibleSteps,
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
    visible: &VisibleSteps,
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
    visible: &VisibleSteps,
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
    visible: &VisibleSteps,
    seen_by_all: &StepSpan,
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
    visible_keys: &StepSpan,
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
pub fn walk_pages<EA: Float, N: Size, K: CodebookStepReader<N>, L: CodebookStepReader<N>>(
    planes: &mut PlaneShuffleDualContract<EA, N>,
    walk: &Walk,
    key: &K,
    value: &L,
    visible: &VisibleSteps,
    seen_by_all: &StepSpan,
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
fn step_page<EA: Float, N: Size, K: CodebookStepReader<N>, L: CodebookStepReader<N>>(
    planes: &mut PlaneShuffleDualContract<EA, N>,
    page: &Region,
    page_keys: &K,
    page_values: &L,
    visible: &VisibleSteps,
    visible_keys: &StepSpan,
    seen_by_all: &StepSpan,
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
fn step_in_page<EA: Float, N: Size, K: CodebookStepReader<N>, L: CodebookStepReader<N>>(
    planes: &mut PlaneShuffleDualContract<EA, N>,
    in_page: &Walk,
    page_keys: &K,
    page_values: &L,
    visible: &VisibleSteps,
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
pub fn walk_reading_ahead<
    EA: Float,
    N: Size,
    K: CodebookStepReader<N>,
    L: CodebookStepReader<N>,
>(
    planes: &mut PlaneShuffleDualContract<EA, N>,
    walk: &Walk,
    key: &K,
    value: &L,
    visible: &VisibleSteps,
    seen_by_all: &StepSpan,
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
fn walk_reading_ahead_nonempty<
    EA: Float,
    N: Size,
    K: CodebookStepReader<N>,
    L: CodebookStepReader<N>,
>(
    planes: &mut PlaneShuffleDualContract<EA, N>,
    walk: &Walk,
    count: usize,
    key: &K,
    value: &L,
    visible: &VisibleSteps,
    seen_by_all: &StepSpan,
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
fn walk_step<EA: Float, N: Size, K: CodebookStepReader<N>, L: CodebookStepReader<N>>(
    planes: &mut PlaneShuffleDualContract<EA, N>,
    step: &Region,
    keys: &K,
    values: &L,
    visible: &VisibleSteps,
    seen_by_all: &StepSpan,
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
fn step_region<EA: Float, N: Size, K: CodebookStepReader<N>, L: CodebookStepReader<N>>(
    planes: &mut PlaneShuffleDualContract<EA, N>,
    step: &Region,
    keys: &K,
    values: &L,
    visible: &VisibleSteps,
    #[comptime] checked: bool,
) {
    for plane in step {
        planes.step::<K, L>(&plane, keys, values, visible, checked);
    }
}

/// The entry `key` is cut with at step `index` of `walk`, for the plane this worker runs there.
#[cube]
fn plane_page_entry<N: Size, K: CodebookStepReader<N>>(
    walk: &Walk,
    key: &K,
    index: usize,
) -> PageEntry {
    let mut entry = PageEntry::unlisted();
    for plane in walk.region(index) {
        entry = key.read_page_entry(&plane);
    }

    entry
}
