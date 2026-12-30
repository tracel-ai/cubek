use super::cells::{window_cells, write_window_cells, zeroed};
use super::plan::CubeStagedRegistersDualContractPlan;
use crate::dual_contract::walkers::{is_region_unmasked, step_max, step_weight};
use crate::dual_contract::{D, DV, G, Q, S, StepSpan, VisibleSteps};
use cubecl::tile::procedural::Procedural;
use cubecl::tile::{Dimension, Level, Region, StageStorage, Tile, Walk};
use cubecl::{self as cubecl, cube, prelude::*};

/// The depth its planes' own levels are placed at: below the level that deals the planes.
const PLANE_DEPTH: usize = 1;

/// Every plane's rows of a cube while it walks the keys: each unit's block of its plane's output in
/// its registers, and the softmax state of the one row it owns. The scores and the probabilities
/// cross the units through windows of shared memory, met on `sync_cube`.
#[derive(CubeType)]
pub struct CubeRegistersDualContract<EA: Float> {
    /// This unit's block of its plane's rows of the output, undivided, its rows one after another.
    sum: Array<EA>,
    /// The largest score of the row this unit owns, in log2-space.
    max: Array<EA>,
    /// The sum of its row's unnormalized probabilities.
    total: Array<EA>,
    /// The staged query.
    query: Tile,
    /// A stage's scores of every plane's rows, then their probabilities in the same cells.
    scores: Tile,
    /// What each row's sum is multiplied by next.
    factors: Tile,
    /// What brings a stage's scores to log2-space.
    scale: EA,
    #[cube(comptime)]
    plan: CubeStagedRegistersDualContractPlan,
}

#[cube]
impl<EA: Float> CubeRegistersDualContract<EA> {
    /// Every plane's rows over `walk` before any key: `query` staged for all of them, the output
    /// at zero, and each row's softmax empty. `scale` is what a dot of the staged query and a staged
    /// key is multiplied by.
    ///
    /// # Assumptions
    ///
    /// - A cube barrier comes between this call and the first [`step`](Self::step), which reads the
    ///   staged query.
    pub fn open(
        walk: &Walk,
        query: &Tile,
        scale: EA,
        #[comptime] plan: CubeStagedRegistersDualContractPlan,
    ) -> Self {
        let storage = comptime!(plan.storage(&query.space()));
        let mut staged = query.stage_for(walk, storage, None);
        staged.copy_from(query);

        let scores = Tile::scratch::<EA>(
            walk,
            comptime!(vec![G, Q, S]),
            comptime!(plan.storage(&plan.score_space())),
        );
        let factors = Tile::scratch::<EA>(
            walk,
            comptime!(vec![G, Q]),
            comptime!(StageStorage::STRIDED),
        );

        let sum = zeroed::<EA>(comptime!(plan.unit_sum_count()));

        let mut max = Array::<EA>::new(1usize);
        let mut total = Array::<EA>::new(1usize);
        max[0] = EA::min_value();
        total[0] = EA::from_int(0);

        CubeRegistersDualContract::<EA> {
            sum,
            max,
            total,
            query: staged,
            scores,
            factors,
            scale: scale * EA::new(core::f64::consts::LOG2_E),
            plan,
        }
    }

    /// One stage of keys taken into `plane`'s rows: its scores, each row's softmax over them, and
    /// the values weighed by its probabilities. `plane` is this plane's region of the stage, `keys`
    /// and `values` the stage.
    ///
    /// # Assumptions
    ///
    /// - Every unit of the cube calls it together.
    /// - `seen_by_all` holds keys every query of the cube's box sees.
    ///
    /// # Guarantees
    ///
    /// - A key a query does not see adds nothing to its row.
    pub fn step(
        &mut self,
        plane: &Region,
        keys: &Tile,
        values: &Tile,
        visible: &VisibleSteps,
        seen_by_all: &StepSpan,
    ) {
        self.score(plane, &keys.at(plane));
        sync_cube();

        self.take_softmax(plane, visible, seen_by_all);
        sync_cube();

        self.rescale(plane);
        self.add_values(plane, &values.at(plane));
    }

    /// `plane`'s rows divided by their softmax's sums and drained into `out`, the cube's window of
    /// the output, multiplied by `value_scale`; a row that saw no key is zero.
    pub fn store(&mut self, plane: &Region, out: &Tile, value_scale: &Tile) {
        // Every unit is past its last read of the factors before one is written.
        sync_cube();
        let total = self.total[0];
        let normalizer = select(
            total > EA::from_int(0),
            EA::from_int(1) / total,
            EA::from_int(0),
        );
        self.write_row(&self.factors.at(plane), normalizer);
        sync_cube();

        self.rescale(plane);
        self.write_sum(&out.at(plane), EA::cast_from(value_scale.whole()));
    }

    /// Each row's logsumexp written into `logsumexp`, the cube's window of it, by the unit that
    /// owns the row; the least value for a row that saw no key.
    pub fn store_logsumexp(&self, plane: &Region, logsumexp: &Tile) {
        let (max, total) = (self.max[0], self.total[0]);
        let ln_2 = EA::new(core::f64::consts::LN_2);
        let value = select(
            total > EA::from_int(0),
            max * ln_2 + total.ln(),
            EA::min_value(),
        );
        self.write_row(&logsumexp.at(plane), value);
    }
}

#[cube]
impl<EA: Float> CubeRegistersDualContract<EA> {
    /// The plane's scores of a stage's `keys`, its window of them, written into its window: each
    /// unit contracts its block of rows and keys along the head dim, a step of it at a time.
    fn score(&self, plane: &Region, keys: &Tile) {
        let plan = comptime!(self.plan);
        let levels = comptime!(plan.score_levels());
        let query = self
            .query
            .at(plane)
            .with_levels(PLANE_DEPTH, levels.clone());
        let keys = keys.with_levels(PLANE_DEPTH, levels.clone());

        let mut scores = zeroed::<EA>(comptime!(plan.unit_score_count()));
        for step in plane_walk(plan, comptime!(vec![Q, S, D]), levels) {
            score_step::<EA>(&mut scores, &step, &query, &keys, plan);
        }

        // Every unit is past its last read of the previous stage's probabilities.
        sync_cube();
        self.write_scores(plane, &scores);
    }

    /// `scores`, this unit's block of its plane's, written into the plane's window of them.
    fn write_scores(&self, plane: &Region, scores: &Array<EA>) {
        let plan = comptime!(self.plan);
        let levels = comptime!(plan.score_block_levels());
        let window = self
            .scores
            .at(plane)
            .with_levels(PLANE_DEPTH, levels.clone());
        let keys = comptime!(plan.unit_key_count());

        for cells in plane_walk(plan, comptime!(vec![Q, S]), levels).unrolled() {
            let score = scores[cells.coord(Q) * keys + cells.coord(S)];
            for unit in &cells {
                let mut cell = window.at(&unit);
                cell.flat_mut::<EA, Const<1>>()
                    .write(0usize, Vector::cast_from(score));
            }
        }
    }

    /// The scores of the one row this unit owns turned into its probabilities in place, under the
    /// row's running max, and what its sum is multiplied by to stay under it.
    fn take_softmax(&mut self, plane: &Region, visible: &VisibleSteps, seen_by_all: &StepSpan) {
        let keys = comptime!(self.plan.stage_key_count);

        if is_region_unmasked(visible, seen_by_all, plane, keys, keys) {
            self.take_row_softmax(plane, visible, false);
        } else {
            self.take_row_softmax(plane, visible, true);
        }
    }

    /// `take_softmax`, each key checked against what the row's query sees where `checked`.
    fn take_row_softmax(
        &mut self,
        plane: &Region,
        visible: &VisibleSteps,
        #[comptime] checked: bool,
    ) {
        let plan = comptime!(self.plan);
        let keys = plan.stage_key_count;
        let levels = comptime!(plan.owned_row_levels());
        let window = self
            .scores
            .at(plane)
            .with_levels(PLANE_DEPTH, levels.clone());
        let head = plane.origin(G) as u32;
        let first_key = plane.origin(S);
        let biased = visible.is_distance_biased();

        for row in plane_walk(plan, comptime!(vec![Q]), levels) {
            let query = (plane.origin(Q) + row.origin(Q)) as u32;
            let mut cells = window.at(&row);
            let mut scores = window_cells::<EA, EA>(&cells, keys);

            let before = self.max[0];
            let mut after = before;
            #[unroll]
            for s in 0..keys {
                let key = (first_key + s) as u32;
                let mut score = scores[s] * self.scale;
                if comptime!(biased) {
                    score += visible.seen_bias::<EA>(head, query, key)
                        * EA::new(core::f64::consts::LOG2_E);
                }
                after = step_max::<EA>(after, score, visible, head, query, key, checked);
                scores[s] = score;
            }

            let mut added = EA::from_int(0);
            #[unroll]
            for s in 0..keys {
                let key = (first_key + s) as u32;
                let weight =
                    step_weight::<EA>(scores[s], after, visible, head, query, key, checked);
                scores[s] = weight;
                added += weight;
            }
            write_window_cells::<EA>(&mut cells, &scores, keys);

            let correction = (before - after).exp2();
            self.max[0] = after;
            self.total[0] = self.total[0] * correction + added;
            self.write_row(&self.factors.at(plane), correction);
        }
    }

    /// This unit's rows of the sum multiplied by their factors.
    fn rescale(&mut self, plane: &Region) {
        let plan = comptime!(self.plan);
        let levels = comptime!(plan.summed_row_levels());
        let window = self
            .factors
            .at(plane)
            .with_levels(PLANE_DEPTH, levels.clone());
        let values = comptime!(plan.unit_value_count());

        for rows in plane_walk(plan, comptime!(vec![Q, DV]), levels).unrolled() {
            let row = rows.coord(Q);
            for unit in &rows {
                let factor = window.at(&unit);
                let factor = factor.flat::<EA, Const<1>>().read(0usize).extract(0usize);
                #[unroll]
                for value in 0..values {
                    self.sum[row * values + value] *= factor;
                }
            }
        }
    }

    /// The probabilities in the plane's window times the stage's `values`, its window of them,
    /// added into the sum: each unit contracts its block along the keys, a step of them at a time.
    /// Every row reads the same values, and every value of a row the same probability.
    fn add_values(&mut self, plane: &Region, values: &Tile) {
        let plan = comptime!(self.plan);
        let levels = comptime!(plan.value_levels());
        let probabilities = self
            .scores
            .at(plane)
            .with_levels(PLANE_DEPTH, levels.clone());
        let values = values.with_levels(PLANE_DEPTH, levels.clone());

        for step in plane_walk(plan, comptime!(vec![Q, S, DV]), levels) {
            self.add_step(&step, &probabilities, &values);
        }
    }

    /// [`add_values`](Self::add_values) over one step of keys.
    fn add_step(&mut self, step: &Region, probabilities: &Tile, values: &Tile) {
        let plan = comptime!(self.plan);
        let (rows, keys) = comptime!((plan.units_along_values, plan.value_depth));
        let columns = comptime!(plan.unit_value_count());
        let define!(Staged) = plan.staged_value;

        let mut weights = Array::<EA>::new(comptime!(rows * keys));
        for cells in step.walk().unrolled() {
            let row = cells.coord(Q);
            for unit in &cells {
                let read = window_cells::<EA, EA>(&probabilities.at(&unit), keys);
                #[unroll]
                for key in 0..keys {
                    weights[row * keys + key] = read[key];
                }
            }
        }

        for unit in &step.walk().region(0) {
            let read = window_cells::<EA, Staged>(&values.at(&unit), comptime!(keys * columns));
            #[unroll]
            for key in 0..keys {
                #[unroll]
                for row in 0..rows {
                    let weight = weights[row * keys + key];
                    #[unroll]
                    for column in 0..columns {
                        let cell = row * columns + column;
                        self.sum[cell] = fma(weight, read[key * columns + column], self.sum[cell]);
                    }
                }
            }
        }
    }

    /// This unit's block of the sum times `scale` written into `out`, its plane's window of the
    /// output.
    fn write_sum(&self, out: &Tile, scale: EA) {
        let plan = comptime!(self.plan);
        let levels = comptime!(plan.output_levels());
        let out = out.with_levels(PLANE_DEPTH, levels.clone());
        let columns = comptime!(plan.unit_value_count());
        let define!(Written) = plan.written;

        for rows in plane_walk(plan, comptime!(vec![Q, DV]), levels).unrolled() {
            let row = rows.coord(Q);
            for unit in &rows {
                for cell in unit.walk().unrolled() {
                    let sum = self.sum[row * columns + cell.coord(DV)];
                    let mut written = out.at(&cell);
                    written
                        .flat_mut::<Written, Const<1>>()
                        .write(0usize, Vector::cast_from(sum * scale));
                }
            }
        }
    }

    /// `value` written into the one cell of `rows`, a plane's window of a value a row, whose row
    /// this unit owns.
    fn write_row(&self, rows: &Tile, value: EA) {
        let plan = comptime!(self.plan);
        let levels = comptime!(plan.owned_row_levels());
        let rows = rows.with_levels(PLANE_DEPTH, levels.clone());
        for row in plane_walk(plan, comptime!(vec![Q]), levels) {
            let mut row = rows.at(&row);
            row.flat_mut::<EA, Const<1>>()
                .write(0usize, Vector::cast_from(value));
        }
    }
}

/// The walk of `levels` over the box of `dimensions` one plane takes of one stage: a product's own
/// grid, which the plane's windows are placed in.
#[cube]
fn plane_walk(
    #[comptime] plan: CubeStagedRegistersDualContractPlan,
    #[comptime] dimensions: Vec<Dimension>,
    #[comptime] levels: Vec<Level>,
) -> Walk {
    Procedural::zero::<f32>(comptime!(plan.plane_space().subspace(&dimensions)))
        .tile::<f32>()
        .with_levels(PLANE_DEPTH, levels)
        .walk()
}

/// One step of the head dim added into `scores`, a unit's block of them, its rows one after another:
/// each cell is a chain of multiply-adds, one register however much the step holds. `step` numbers
/// its cells a row's keys after another's.
#[cube]
fn score_step<EA: Float>(
    scores: &mut Array<EA>,
    step: &Region,
    query: &Tile,
    keys: &Tile,
    #[comptime] plan: CubeStagedRegistersDualContractPlan,
) {
    let (row_count, key_count) = comptime!((plan.units_along_keys, plan.unit_key_count()));
    let depth = comptime!(plan.score_depth);
    let define!(Query) = plan.staged_query;
    let define!(Key) = plan.staged_key;
    let cells = step.walk();

    let mut row_values = Array::<EA>::new(comptime!(row_count * depth));
    #[unroll]
    for row in 0..row_count {
        for unit in &cells.region(comptime!(row * key_count)) {
            let read = window_cells::<EA, Query>(&query.at(&unit), depth);
            #[unroll]
            for d in 0..depth {
                row_values[row * depth + d] = read[d];
            }
        }
    }

    let mut key_values = Array::<EA>::new(comptime!(key_count * depth));
    #[unroll]
    for key in 0..key_count {
        for unit in &cells.region(key) {
            let read = window_cells::<EA, Key>(&keys.at(&unit), depth);
            #[unroll]
            for d in 0..depth {
                key_values[key * depth + d] = read[d];
            }
        }
    }

    #[unroll]
    for d in 0..depth {
        #[unroll]
        for row in 0..row_count {
            #[unroll]
            for key in 0..key_count {
                let cell = row * key_count + key;
                scores[cell] = fma(
                    row_values[row * depth + d],
                    key_values[key * depth + d],
                    scores[cell],
                );
            }
        }
    }
}
