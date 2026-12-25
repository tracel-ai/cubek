use super::keys::RoundedKeys;
use super::plan::{CubeStagedIntegerAttentionPlan, LINE_WORDS, LINES_PER_SCALE};
use super::rounding::{BlockRounding, CODES_PER_WORD, largest_magnitude_bits, rounded_word};
use crate::attention::cube::cells::{window_cells, write_window_cells, zeroed};
use crate::attention::walkers::is_region_unmasked;
use crate::attention::{D, DV, G, KeySpan, Q, S, VisibleKeys};
use crate::small_integer::{INTEGER_ORIGIN_BITS, small_integer_to_float};
use cubecl::tile::procedural::Procedural;
use cubecl::tile::space::UnitShare;
use cubecl::tile::{Level, Monoid, Region, Space, Tile, Walk};
use cubecl::{self as cubecl, cube, prelude::*};

/// The depth its planes' own levels are placed at: below the level that deals the planes.
const PLANE_DEPTH: usize = 1;

/// Every plane's rows of a cube while it walks the keys: the codes and the softmax state of the row
/// each unit owns, and its part of the output of a few rows. The probabilities cross the units
/// through a window of shared memory each plane fills and reads alone, met on `sync_plane`.
#[derive(CubeType)]
pub struct IntegerScoredRows<EA: Float> {
    /// The codes of the row this unit owns.
    codes: Array<i32>,
    /// What the dot of each block of them with a key's, under the key's scale, is multiplied by to
    /// land in log2-space.
    scales: Array<f32>,
    /// This unit's part of its rows of the output, undivided, one row after another.
    sum: Array<EA>,
    /// The largest score of the row this unit owns, in log2-space.
    max: Array<EA>,
    /// The sum of its row's unnormalized probabilities, over the keys it owns the row for.
    total: Array<EA>,
    /// The cell of the plane's window that holds the score of the row this unit owns against the
    /// first key it owns it for. The cells hold a key's rows side by side, so its next key lies a
    /// unit count further.
    first_owned_cell: usize,
    /// The first row of its plane this unit sums a part of.
    first_summed_row: usize,
    /// A stage's probabilities of every plane's rows, unnormalized.
    weights: Tile,
    #[cube(comptime)]
    plan: CubeStagedIntegerAttentionPlan,
}

#[cube]
impl<EA: Float> IntegerScoredRows<EA> {
    /// Every plane's rows over `walk` before any key: the row of `query` each unit owns rounded,
    /// the output at zero, and each row's softmax empty. `scale` is what a dot of a query and a key
    /// is multiplied by.
    pub fn open(
        walk: &Walk,
        query: &Tile,
        scale: EA,
        #[comptime] plan: CubeStagedIntegerAttentionPlan,
    ) -> Self {
        let weights = Tile::scratch::<EA>(
            walk,
            comptime!(vec![G, S, Q]),
            comptime!(plan.score_storage()),
        );
        let mut max = Array::<EA>::new(1usize);
        let mut total = Array::<EA>::new(1usize);
        max[0] = EA::min_value();
        total[0] = EA::from_int(0);

        let mut first_owned_cell = 0usize;
        let owned = plane_walk(
            comptime!(plan.plane_space(plan.head_dim_count).subspace(&[S, Q])),
            comptime!(plan.owned_score_levels()),
        );
        for unit in &owned.region(0) {
            first_owned_cell = unit.coord(S) * comptime!(plan.plane_row_count()) + unit.coord(Q);
        }
        let mut first_summed_row = 0usize;
        let summed = plane_walk(
            comptime!(plan.plane_space(plan.head_dim_count).subspace(&[Q, DV])),
            comptime!(plan.output_levels()),
        );
        for unit in &summed.region(0) {
            first_summed_row = unit.coord(Q) * comptime!(plan.unit_row_count);
        }

        let mut codes = Array::<i32>::new(comptime!(plan.key_words()));
        let mut scales = Array::<f32>::new(comptime!(plan.block_count()));
        for plane in walk.planes() {
            round_owned_row(&mut codes, &mut scales, &query.at(&plane), plan);
        }
        let to_log2 = f32::cast_from(scale) * core::f32::consts::LOG2_E;
        #[unroll]
        for block in 0..comptime!(plan.block_count()) {
            scales[block] *= to_log2;
        }

        IntegerScoredRows::<EA> {
            codes,
            scales,
            sum: zeroed::<EA>(comptime!(plan.unit_row_count * plan.value_part_count())),
            max,
            total,
            first_owned_cell,
            first_summed_row,
            weights,
            plan,
        }
    }

    /// One stage of keys taken into `plane`'s rows: its scores, each row's softmax over them, and
    /// the values weighed by its probabilities. `plane` is this plane's region of the stage, `keys`
    /// and `values` the stage.
    ///
    /// # Assumptions
    ///
    /// - Every unit of the cube calls it together, after a barrier past the previous call.
    /// - `seen_by_all` holds keys every query of the cube's box sees.
    ///
    /// # Guarantees
    ///
    /// - A key a query does not see adds nothing to its row.
    pub fn step(
        &mut self,
        plane: &Region,
        keys: &RoundedKeys,
        values: &Tile,
        visible: &VisibleKeys,
        seen_by_all: &KeySpan,
    ) {
        self.score(plane, keys);
        self.take_softmax(plane, visible, seen_by_all);
        sync_plane();
        self.add_values(plane, &values.at(plane));
    }

    /// `plane`'s rows divided by their softmax's sums and drained into `out`, the cube's window of
    /// the output, multiplied by `value_scale`; a row that saw no key is zero.
    pub fn store(&mut self, plane: &Region, out: &Tile, value_scale: &Tile) {
        self.total[0] = self.across_owners(self.total[0], Monoid::Sum);
        let total = self.total[0];
        let normalizer = select(
            total != EA::from_int(0),
            EA::from_int(1) / total,
            EA::from_int(0),
        );
        // The plane is past its last read of the window before a factor is written there.
        sync_plane();
        self.rescale(plane, normalizer * EA::cast_from(value_scale.whole()));
        self.write_sum(&out.at(plane));
    }

    /// Each row's logsumexp written into `logsumexp`, the cube's window of it, by one unit a row;
    /// the least value for a row that saw no key.
    ///
    /// # Assumptions
    ///
    /// - The rows are stored ([`store`](Self::store)).
    pub fn store_logsumexp(&self, plane: &Region, logsumexp: &Tile) {
        let plan = comptime!(self.plan);
        let (max, total) = (self.max[0], self.total[0]);
        let value = select(
            total != EA::from_int(0),
            max * EA::new(core::f64::consts::LN_2) + total.ln(),
            EA::min_value(),
        );
        // The owner of a row for the stage's first key writes it.
        if self.first_owned_cell < comptime!(plan.plane_row_count()) {
            let mut rows = logsumexp.at(plane);
            rows.flat_mut::<EA, Const<1>>()
                .write(self.first_owned_cell, Vector::cast_from(value));
        }
    }
}

#[cube]
impl<EA: Float> IntegerScoredRows<EA> {
    /// The scores, in log2-space, of the row this unit owns against its turn of a stage's `keys`,
    /// written into its cells of the plane's window.
    fn score(&self, plane: &Region, keys: &RoundedKeys) {
        let plan = comptime!(self.plan);
        let levels = comptime!(plan.owned_row_levels(plan.key_words(), LINE_WORDS));
        let codes = keys.codes.with_levels(PLANE_DEPTH, levels.clone());
        let scales = keys.scales.with_levels(PLANE_DEPTH, levels.clone());
        let key_steps = plane_walk(
            comptime!(plan.plane_space(plan.key_words()).subspace(&[S, Q, D])),
            levels,
        );
        let mut window = self.weights.at(plane);
        let mut cells = window.flat_mut::<EA, Const<1>>();

        #[unroll]
        for step in 0..comptime!(plan.score_step_count()) {
            let step_keys = key_steps.region(step).walk();
            let mut scores = Array::<EA>::new(comptime!(plan.scored_key_count));
            #[unroll]
            for key in 0..comptime!(plan.scored_key_count) {
                scores[key] = self.score_key(&step_keys.region(key), &codes, &scales);
            }
            #[unroll]
            for key in 0..comptime!(plan.scored_key_count) {
                let owned = comptime!(step * plan.scored_key_count + key);
                cells.write(self.owned_cell(owned), Vector::cast_from(scores[key]));
            }
        }
    }

    /// The score of the row this unit owns against the key whose codes it reads at `key`: the dots of
    /// their blocks, each under the scales of both.
    fn score_key(&self, key: &Region, codes: &Tile, scales: &Tile) -> EA {
        let plan = comptime!(self.plan);
        let mut score = 0.0f32;
        for unit in key {
            let lines = unit.walk();
            let scales = scales.at(&lines.region(0));
            let scales = scales.flat::<f32, Const<1>>();
            #[unroll]
            for block in 0..comptime!(plan.block_count()) {
                let dot = self.dot_block(&lines, codes, block) * scales.read(block).extract(0usize);
                score = fma(dot, self.scales[block], score);
            }
        }
        EA::cast_from(score)
    }

    /// The dot of the `block`-th block of the row this unit owns and of the key whose lines of
    /// `codes` `lines` walks, of the codes alone.
    fn dot_block(&self, lines: &Walk, codes: &Tile, #[comptime] block: usize) -> f32 {
        let mut dot = INTEGER_ORIGIN_BITS.runtime();
        #[unroll]
        for line in 0..LINES_PER_SCALE {
            let line = comptime!(block * LINES_PER_SCALE + line);
            let window = codes.at(&lines.region(line));
            let read = window.flat::<u32, Const<LINE_WORDS>>().read(0usize);
            let read = Vector::<i32, Const<LINE_WORDS>>::reinterpret(read);
            #[unroll]
            for word in 0..LINE_WORDS {
                let own = self.codes[comptime!(line * LINE_WORDS + word)];
                dot = dp4a(own, read.extract(word), dot);
            }
        }
        small_integer_to_float(dot)
    }

    /// The cell of the plane's window that holds the score of the row this unit owns against the
    /// `owned`-th key it owns it for.
    fn owned_cell(&self, #[comptime] owned: usize) -> usize {
        self.first_owned_cell + comptime!(owned * self.plan.unit_count)
    }

    /// The scores of the row this unit owns turned into its probabilities in place, under the row's
    /// running max, and what the plane has summed brought under it.
    fn take_softmax(&mut self, plane: &Region, visible: &VisibleKeys, seen_by_all: &KeySpan) {
        let keys = comptime!(self.plan.stage_key_count);

        if is_region_unmasked(visible, seen_by_all, plane, keys, keys) {
            self.take_row_softmax(plane, visible, false);
        } else {
            self.take_row_softmax(plane, visible, true);
        }
    }

    /// `take_softmax`, each key checked against what the row's query sees where `checked`: one it
    /// does not see scores the least value, which weighs nothing.
    fn take_row_softmax(
        &mut self,
        plane: &Region,
        visible: &VisibleKeys,
        #[comptime] checked: bool,
    ) {
        let plan = comptime!(self.plan);
        let owned = comptime!(plan.owned_key_count());
        let rows = comptime!(plan.plane_row_count());
        let mut window = self.weights.at(plane);
        let head = plane.origin(G) as u32;
        let query = (plane.origin(Q) + self.first_owned_cell % rows) as u32;
        let first_key = plane.origin(S) + self.first_owned_cell / rows;
        let biased = visible.is_distance_biased();

        let before = self.max[0];
        let mut after = before;
        let mut seen = Array::<EA>::new(owned);
        let scores = window.flat::<EA, Const<1>>();
        #[unroll]
        for s in 0..owned {
            let key = (first_key + s * comptime!(plan.owner_count())) as u32;
            let mut score = scores.read(self.owned_cell(s)).extract(0usize);
            if comptime!(biased) {
                score +=
                    visible.seen_bias::<EA>(head, query, key) * EA::new(core::f64::consts::LOG2_E);
            }
            if checked {
                score = select(visible.sees(head, query, key), score, EA::min_value());
            }
            after = max(after, score);
            seen[s] = score;
        }
        let after = self.across_owners(after, Monoid::Max);

        if plane_any(after != before) {
            let correction = (before - after).exp2();
            self.total[0] *= correction;
            self.rescale(plane, correction);
        }
        self.max[0] = after;

        let mut added = EA::from_int(0);
        let mut weights = window.flat_mut::<EA, Const<1>>();
        #[unroll]
        for s in 0..owned {
            let mut weight = (seen[s] - after).exp2();
            if checked {
                // A NaN is seen: it differs from every number.
                weight = select(seen[s] != EA::min_value(), weight, EA::from_int(0));
            }
            added += weight;
            weights.write(self.owned_cell(s), Vector::cast_from(weight));
        }
        self.total[0] += added;
    }

    /// `value` of the row this unit owns combined with those of its other owners.
    fn across_owners(&self, value: EA, #[comptime] monoid: Monoid) -> EA {
        let share = comptime!(UnitShare::Group {
            unit_bits: self.plan.owner_bits()
        });
        share
            .reduce::<Vector<EA, Const<1>>>(Vector::cast_from(value), monoid)
            .extract(0usize)
    }

    /// This unit's part of its rows of the output, each multiplied by the `factor` of the units that
    /// own it, which crosses in their first cells of the plane's window.
    ///
    /// # Assumptions
    ///
    /// - No unit still reads the window, and the plane met since one last wrote another's cells.
    fn rescale(&mut self, plane: &Region, factor: EA) {
        let plan = comptime!(self.plan);
        let values = comptime!(plan.value_part_count());
        let mut window = self.weights.at(plane);
        window
            .flat_mut::<EA, Const<1>>()
            .write(self.first_owned_cell, Vector::cast_from(factor));
        sync_plane();
        let factors = self.row_weights(&window, self.first_summed_row);
        sync_plane();
        #[unroll]
        for row in 0..comptime!(plan.unit_row_count) {
            #[unroll]
            for value in 0..values {
                self.sum[row * values + value] *= factors[row];
            }
        }
    }

    /// The cells of the rows this unit sums, the first at `first` of `window`, its plane's window.
    fn row_weights(&self, window: &Tile, first: usize) -> Array<EA> {
        let rows = comptime!(self.plan.unit_row_count);
        let cells = window.flat::<EA, Const<1>>();
        let mut held = Array::<EA>::new(rows);
        #[unroll]
        for row in 0..rows {
            held[row] = cells.read(first + row).extract(0usize);
        }
        held
    }

    /// The probabilities in the plane's window times the stage's `values`, its window of them, added
    /// into the sum: each unit takes its part of the values of every key.
    fn add_values(&mut self, plane: &Region, values: &Tile) {
        let plan = comptime!(self.plan);
        let value_levels = comptime!(plan.value_levels());
        let weights = self.weights.at(plane);
        let rows = comptime!(plan.plane_row_count());
        let values = values.with_levels(PLANE_DEPTH, value_levels.clone());
        let space = comptime!(plan.plane_space(plan.head_dim_count).subspace(&[Q, S, DV]));
        let value_steps = plane_walk(space, value_levels);

        for step in 0..value_steps.total() {
            let step_values = value_steps.region(step).walk();
            let first = self.first_summed_row + step * comptime!(plan.summed_key_count * rows);
            #[unroll]
            for key in 0..comptime!(plan.summed_key_count) {
                let held = self.row_weights(&weights, first + comptime!(key * rows));
                self.add_key(&held, &step_values.region(key), &values);
            }
        }
    }

    /// The values of one key, whose lines `lines` holds, times its probability of each row in
    /// `weights`, added into the sum.
    fn add_key(&mut self, weights: &Array<EA>, lines: &Region, values: &Tile) {
        let plan = comptime!(self.plan);
        let rows = comptime!(plan.unit_row_count);
        let line_count = comptime!(plan.value_lines_of_part());
        let width = comptime!(plan.value_line_count);
        let define!(Staged) = plan.staged_value;

        #[unroll]
        for line in 0..line_count {
            for unit in &lines.walk().region(line) {
                let read = window_cells::<EA, Staged>(&values.at(&unit), width);
                #[unroll]
                for row in 0..rows {
                    #[unroll]
                    for value in 0..width {
                        let cell = comptime!((row * line_count + line) * width + value);
                        self.sum[cell] = fma(weights[row], read[value], self.sum[cell]);
                    }
                }
            }
        }
    }

    /// This unit's part of the sum written into `out`, its plane's window of the output, a line at a
    /// time.
    fn write_sum(&self, out: &Tile) {
        let plan = comptime!(self.plan);
        let levels = comptime!(plan.output_levels());
        let out = out.with_levels(PLANE_DEPTH, levels.clone());
        let lines = plane_walk(
            comptime!(plan.plane_space(plan.head_dim_count).subspace(&[Q, DV])),
            levels,
        );
        let line_count = comptime!(plan.value_lines_of_part());
        let width = comptime!(plan.value_line_count);
        let define!(Written) = plan.written;

        #[unroll]
        for line in 0..line_count {
            for unit in &lines.region(line) {
                #[unroll]
                for row in 0..comptime!(plan.unit_row_count) {
                    let mut cells = Array::<EA>::new(width);
                    #[unroll]
                    for value in 0..width {
                        cells[value] =
                            self.sum[comptime!((row * line_count + line) * width + value)];
                    }
                    let mut written = out.at(&unit.walk().region(row));
                    write_window_cells::<EA, Written>(&mut written, &cells, width);
                }
            }
        }
    }
}

/// The row of `query`, its plane's window of it, this unit owns, rounded into `codes`, and what the
/// codes of each block of it are multiplied by to be read back into `scales`. Every block is read
/// twice, so that no unit holds it unrounded.
#[cube]
fn round_owned_row(
    codes: &mut Array<i32>,
    scales: &mut Array<f32>,
    query: &Tile,
    #[comptime] plan: CubeStagedIntegerAttentionPlan,
) {
    let values = comptime!(LINE_WORDS * CODES_PER_WORD);
    let levels = comptime!(plan.owned_row_levels(plan.head_dim_count, values));
    let query = query.with_levels(PLANE_DEPTH, levels.clone());
    let walk = plane_walk(
        comptime!(plan.plane_space(plan.head_dim_count).subspace(&[S, Q, D])),
        levels,
    );
    let define!(Query) = plan.query;

    for unit in &walk.region(0).walk().region(0) {
        let row = unit.walk();
        #[unroll]
        for block in 0..comptime!(plan.block_count()) {
            let mut largest = 0u32;
            #[unroll]
            for line in 0..LINES_PER_SCALE {
                let line = row.region(comptime!(block * LINES_PER_SCALE + line));
                let read = window_cells::<f32, Query>(&query.at(&line), values);
                largest = largest_magnitude_bits(largest, &read, values);
            }
            let rounding = BlockRounding::of(largest);
            #[unroll]
            for line in 0..LINES_PER_SCALE {
                let line = comptime!(block * LINES_PER_SCALE + line);
                let read = window_cells::<f32, Query>(&query.at(&row.region(line)), values);
                #[unroll]
                for word in 0..LINE_WORDS {
                    codes[comptime!(line * LINE_WORDS + word)] =
                        i32::reinterpret(rounded_word(&read, word, &rounding));
                }
            }
            scales[block] = rounding.scale;
        }
    }
}

/// The walk of `levels` over `space`, the box one plane takes of one stage: a product's own grid,
/// which the plane's windows are placed in.
#[cube]
fn plane_walk(#[comptime] space: Space, #[comptime] levels: Vec<Level>) -> Walk {
    Procedural::zero::<f32>(space)
        .tile::<f32>()
        .with_levels(PLANE_DEPTH, levels)
        .walk()
}
