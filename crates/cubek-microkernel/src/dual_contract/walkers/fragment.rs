use crate::dual_contract::plane::{LhsHolder, PlaneFragmentDualContractMicrokernel, ScoreHolder};
use crate::dual_contract::{DV, G, Q, S};
use crate::matmul::MatmulOperands;
use crate::matmul::plane::PlaneFragmentMatmulMicrokernel;
use core::marker::PhantomData;
use cubecl::tile::ops::softmax::OnlineSoftmax;
use cubecl::tile::stage::FragmentLoads;
use cubecl::tile::{Dimension, Level, Region, Scratch, Semiring, StageStorage, Tile, Walk};
use cubecl::{self as cubecl, cube, prelude::*};

/// The keys and values a plane fragment attention stages, each without the scale it is multiplied
/// by whole, factored out of it ([`Tile::factor`]): a stage of values under a scale would round
/// them scaled, and its fill is one the units cannot hold in registers.
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct StagedCache {
    pub key: Tile,
    pub value: Tile,
    /// The keys' scale, which the softmax reads the score under.
    pub key_scale: Tile,
    /// The values' scale, which the output's sum drains under.
    pub value_scale: Tile,
}

#[cube]
impl StagedCache {
    /// `key` and `value` factored, their scales left to the softmax and to the output's sum. The
    /// outermost scale of `value`, where it has one, is one element.
    pub fn new(key: &Tile, value: &Tile) -> StagedCache {
        let (key, key_scale) = key.factor();
        let (value, value_scale) = value.factor();
        StagedCache {
            key,
            value,
            key_scale,
            value_scale,
        }
    }
}

/// One plane's shared-memory drain windows allocated at cube scope so planes drain their
/// unnormalized partials in turns rather than reserving an output window per plane simultaneously.
///
/// # Assumptions
///
/// - `out` spans `[G = 1, Q = seq_q, DV = val_dim]` row-major in shared memory at the
///   accumulation element, nested at the plane placement depth matching
///   [`PlaneFragmentDualContract::sum_at`] (for example from `smem_box()`).
/// - `max` and `sum` each span `[G = 1, Q = seq_q]` row-major in shared memory at the
///   accumulation element with [`ComputeScope::Plane`](cubecl::tile::space::ComputeScope::Plane)
///   placement.
#[derive(CubeType, Clone)]
pub struct FragmentPartialScratch {
    pub out: Tile,
    pub max: Tile,
    pub sum: Tile,
}

/// Planes running the plane fragment microkernel over staged keys and values: each plane's sum of
/// its rows' outputs in fragments held across the walk, its score where the microkernel keeps it,
/// and the softmax state of its rows, kept where the score is.
#[derive(CubeType)]
pub struct PlaneFragmentDualContract<EA: Float, EV: Float> {
    sum: Tile,
    score: StageScore,
    /// The keys and values its stages are filled from, and the scales its sums take on.
    cache: StagedCache,
    /// The softmax state of every plane's rows: what the cube merges where its planes split the
    /// same rows' keys ([`OnlineSoftmax::normalizer`]).
    softmax: OnlineSoftmax<EA>,
    query: Tile,
    /// The element the values are read in, which the probabilities are cast to.
    #[cube(comptime)]
    probabilities: PhantomData<EV>,
    #[cube(comptime)]
    microkernel: PlaneFragmentDualContractMicrokernel,
    /// The planes its walker lays it over, along each dimension: what the score's own grid is
    /// placed under ([`PlaneFragmentDualContractMicrokernel::score_levels`]).
    #[cube(comptime)]
    planes: Vec<(Dimension, usize)>,
    /// How its products load their fragments: under `Ahead`, a product holds one or two steps of
    /// its contraction in registers rather than all of them.
    #[cube(comptime)]
    fragments: FragmentLoads,
}

#[cube]
impl<EA: Float, EV: Float> PlaneFragmentDualContract<EA, EV> {
    /// Every plane's rows over `walk` before any key: its score placed by the walk, and its sum
    /// opened at zero on `out`, the output it is shaped by, against `value` and the score's
    /// probabilities, and `key` and `value` without their scales, which its stages are filled
    /// from ([`StagedCache`]). `query` is staged, or where the
    /// microkernel holds it in registers the cube's own window of it, which each plane loads here
    /// ([`LhsHolder`]), and `planes` the planes its walker lays it over along each dimension.
    #[allow(clippy::too_many_arguments)]
    pub fn open(
        walk: &Walk,
        query: &Tile,
        out: &Tile,
        key: &Tile,
        value: &Tile,
        #[comptime] microkernel: PlaneFragmentDualContractMicrokernel,
        #[comptime] planes: Vec<(Dimension, usize)>,
        #[comptime] fragments: FragmentLoads,
    ) -> Self {
        let score = StageScore::open::<EA, EV>(walk, query, microkernel);
        let softmax = score.softmax::<EA>(microkernel);
        let cache = StagedCache::new(key, value);
        let sum = Self::open_sum(out, &score, &cache.value, microkernel);
        let query = match microkernel.query_holder() {
            LhsHolder::Stage => query.clone(),
            LhsHolder::Registers => {
                let held = score.held_query(query, microkernel);
                for plane in walk.planes() {
                    held.at(&plane).copy_cast_from(&query.at(&plane));
                }
                held
            }
        };
        PlaneFragmentDualContract::<EA, EV> {
            sum,
            score,
            cache,
            softmax,
            query,
            probabilities: PhantomData,
            microkernel,
            planes,
            fragments,
        }
    }

    /// `plane`, its region of one step of the walk, taken into its rows ([`StageScore::step`]):
    /// its keys and values read from `keys` and `values`, each row seeing those `visible` admits,
    /// scaled by `scale`.
    pub fn step(&mut self, plane: &Region, keys: &Tile, values: &Tile, visible: &Tile, scale: EA) {
        let mut sum = self.sum.at(plane);
        self.score.at(plane).step::<EA, EV>(
            plane,
            &mut sum,
            &mut self.softmax,
            &self.query.at(plane),
            &keys.at(plane),
            &self.cache.key_scale,
            &values.at(plane),
            &visible.at(plane),
            scale,
            comptime!(self.microkernel.score_levels(&self.planes)),
            self.fragments,
            comptime!(self.microkernel.score()),
            comptime!(self.microkernel.value()),
        );
    }

    /// The keys and values its stages are filled from.
    pub fn cache(&self) -> StagedCache {
        self.cache.clone()
    }
    /// `plane`'s rows of the sum its stages' products add into, undivided, under the values'
    /// scale, which it is multiplied by as it drains.
    pub fn sum_at(&self, plane: &Region) -> Tile {
        self.sum.at(plane).mul(&self.cache.value_scale)
    }

    /// `plane`'s rows of the sum, divided by their softmax's normalizer, merged with the planes
    /// sharing its rows ([`OnlineSoftmax::normalizer`]), under the values' scale.
    pub fn normalized_sum_at(&mut self, plane: &Region) -> Tile {
        let sum = self.sum_at(plane);
        let normalizer = self.softmax.normalizer(plane);
        self.score.at(plane).rescale::<EA>(&sum, &normalizer);
        sum
    }

    /// Writes `plane`'s running softmax `max` and `sum` per row into plane-scoped scratch tiles
    /// `max` and `sum` ([`OnlineSoftmax::store_rows`]).
    ///
    /// # Assumptions
    ///
    /// - `plane` is a plane region of the walk this attention was opened over.
    /// - `max` and `sum` are plane-scoped shared-memory tiles of `seq_q` elements at `EA`.
    /// - All units of `plane` call this uniformly.
    ///
    /// # Guarantees
    ///
    /// - Writes every row's running `(max, sum)` of `plane` into `max` and `sum` (visible to the
    ///   plane after `sync_plane()`).
    pub fn store_softmax_rows(&self, plane: &Region, max: &mut Tile, sum: &mut Tile) {
        self.softmax
            .store_rows(&self.score.at(plane).scores(), max, sum);
    }

    /// Rescales `plane`'s unnormalized output sum in place by one factor per row (`factors` holds
    /// one entry for every row of the plane) and returns the rescaled sum tile.
    ///
    /// # Assumptions
    ///
    /// - `plane` is a plane region of the walk this attention was opened over.
    /// - `factors.len() == seq_q`.
    /// - All units of `plane` call this uniformly.
    ///
    /// # Guarantees
    ///
    /// - Multiplies every row `r` of `plane`'s sum by `factors[r]` in registers and returns it.
    pub fn rescale_sum_rows(&mut self, plane: &Region, factors: &Array<EA>) -> Tile {
        let sum = self.sum_at(plane);
        sum.along(DV).mul_every_slice(factors);
        sum
    }

    /// Each plane's rows' logsumexp, `max + ln(sum)` of their scaled scores, written into
    /// `logsumexp`, `region`'s window of it, from their state kept where the score is
    /// ([`OnlineSoftmax::store_logsumexp`]).
    pub fn store_logsumexp(&self, region: &Region, logsumexp: &Tile) {
        let split_values = comptime!(
            self.planes
                .iter()
                .any(|&(dimension, count)| dimension == DV && count > 1)
        );
        #[comptime]
        if split_values {
            for plane in region.planes() {
                if plane.origin(DV) == 0usize {
                    self.softmax.store_logsumexp(
                        &self.score.at(&plane).scores(),
                        &mut logsumexp.at(&plane),
                    );
                }
            }
        } else {
            for plane in region.planes() {
                self.softmax
                    .store_logsumexp(&self.score.at(&plane).scores(), &mut logsumexp.at(&plane));
            }
        }
    }

    /// `plane`'s own rows left undivided in slots through the cube-owned single-plane `scratch`,
    /// the first `rows` of them: row `r`'s output slice starting at `dv_origin` (inside each
    /// `total_value`-wide slot row) at slot `first_slot + r · row_stride` of `slot_out`, and its
    /// running max and sum in `slot_max` and `slot_sum` when `write_state` holds.
    ///
    /// # Assumptions
    ///
    /// - `scratch` satisfies [`FragmentPartialScratch`]'s Assumptions for this plane's configured
    ///   query rows (`seq_q`) and a static [`DV`] value dimension whose extent divides `total_value`
    ///   and is a multiple of `N::value()`.
    /// - `dv_origin` is a multiple of `N::value()`, and `dv_origin + plane_value <= total_value`.
    /// - `plane` has exclusive access to `scratch` for the duration of this call.
    /// - All units of `plane` execute uniformly.
    /// - `plane` is a plane region of the walk this attention was opened over.
    /// - Invoked at most once per `plane` when values carry a scale, because draining applies
    ///   carried value scales to the plane's sum in place.
    /// - `slot_out`, `slot_max`, and `slot_sum` have length covering `first_slot + r * row_stride`
    ///   for every `0 <= r < rows.min(seq_q)`, with `total_value / N::value()` vectors per
    ///   `slot_out` entry.
    ///
    /// # Guarantees
    ///
    /// - Drains `plane`'s unnormalized sum (with the values' scale applied) and, when
    ///   `write_state` holds, softmax `(max, sum)` through `scratch` using only `sync_plane()`,
    ///   and writes the first `rows.min(seq_q)` rows into `slot_out` (and `slot_max`/`slot_sum`
    ///   when `write_state` holds).
    ///
    /// # Panics
    ///
    /// - Panics at expansion time when `scratch.out` violates the Assumption that it spans a
    ///   static [`DV`] dimension, when `plane_value` or `total_value` is not a multiple of
    ///   `N::value()`, or when `scratch` violates [`FragmentPartialScratch`]'s shared-memory
    ///   placement Assumptions required by `drained_into` and `store_rows`.
    #[allow(clippy::too_many_arguments)]
    pub fn store_partial<N: Size>(
        &mut self,
        plane: &Region,
        scratch: &FragmentPartialScratch,
        slot_out: &mut [Vector<EA, N>],
        slot_max: &mut [EA],
        slot_sum: &mut [EA],
        first_slot: usize,
        row_stride: usize,
        rows: usize,
        dv_origin: usize,
        write_state: bool,
        #[comptime] total_value: usize,
    ) {
        self.sum_at(plane).drained_into(&scratch.out);

        let mut max = scratch.max.clone();
        let mut sum = scratch.sum.clone();

        if write_state {
            self.softmax
                .store_rows(&self.score.at(plane).scores(), &mut max, &mut sum);
        }

        // The fragments' cells and the rows' state land in the windows before they are read.
        sync_plane();

        let plane_value = comptime!(scratch.out.space().extent(DV));
        copy_partial_rows::<EA, N>(
            &scratch.out,
            &max,
            &sum,
            slot_out,
            slot_max,
            slot_sum,
            first_slot,
            row_stride,
            rows,
            dv_origin,
            write_state,
            comptime!(self.microkernel.seq_q()),
            plane_value,
            total_value,
        );
    }

    /// The output's accumulator every stage's product adds into, at `EA`, opened at zero on `out`
    /// against what each stage contracts with the value, `score`'s probabilities, its rows scaled
    /// by each stage's correction ([`Tile::rescaled_accumulator`]): where the tile holds it in the
    /// fragment API, a window's sum bounces each correction through the settings' scratch.
    pub fn open_sum(
        out: &Tile,
        score: &StageScore,
        value: &Tile,
        #[comptime] microkernel: PlaneFragmentDualContractMicrokernel,
    ) -> Tile {
        let scratch = comptime!(match microkernel.score_holder_kind() {
            ScoreHolder::Window => microkernel.scratch(),
            ScoreHolder::Fragments => Scratch::None,
        });
        // The element the plane was sized for, which a scaled value read beside keys of another
        // element does not share with its stage.
        let decoded = comptime!(Some(microkernel.read_elements().value));
        let mut sum = out.rescaled_accumulator::<EA>(
            &score.probabilities(),
            value,
            Semiring::SumProd,
            scratch,
            decoded,
        );

        sum.zero();
        sum
    }
}

/// Copy the first `rows.min(seq_q)` drained rows from `out`, `max`, and `sum` into their slots.
#[cube]
fn copy_partial_rows<EA: Float, N: Size>(
    out: &Tile,
    max: &Tile,
    sum: &Tile,
    slot_out: &mut [Vector<EA, N>],
    slot_max: &mut [EA],
    slot_sum: &mut [EA],
    first_slot: usize,
    row_stride: usize,
    rows: usize,
    dv_origin: usize,
    write_state: bool,
    #[comptime] seq_q: usize,
    #[comptime] plane_value: usize,
    #[comptime] total_value: usize,
) {
    let limit = rows.min(seq_q);
    for r in 0..limit {
        copy_partial_row::<EA, N>(
            out,
            max,
            sum,
            slot_out,
            slot_max,
            slot_sum,
            r,
            first_slot + r * row_stride,
            dv_origin,
            write_state,
            plane_value,
            total_value,
        );
    }
}

/// Copy row `row` of `out` (and `max`, `sum` when `write_state` holds) into `slot` of `slot_out`,
/// `slot_max`, and `slot_sum`, storing `N`-wide vectors at offset `dv_origin` inside each
/// `total_value`-wide slot row.
///
/// # Assumptions
///
/// - `row` is within the plane's drained rows, `slot` is in bounds of `slot_out`, `slot_max`,
///   and `slot_sum`, `out` holds `plane_value` elements per row, `dv_origin` is a multiple of
///   `N::value()`, and `plane_value` and `total_value` are multiples of `N::value()`.
#[cube]
fn copy_partial_row<EA: Float, N: Size>(
    out: &Tile,
    max: &Tile,
    sum: &Tile,
    slot_out: &mut [Vector<EA, N>],
    slot_max: &mut [EA],
    slot_sum: &mut [EA],
    row: usize,
    slot: usize,
    dv_origin: usize,
    write_state: bool,
    #[comptime] plane_value: usize,
    #[comptime] total_value: usize,
) {
    let width = N::value();
    comptime! {
        assert!(
            plane_value.is_multiple_of(width),
            "copy_partial_row: plane value dim ({plane_value}) must be a multiple of slot vector width ({width})"
        );
        assert!(
            total_value.is_multiple_of(width),
            "copy_partial_row: total value dim ({total_value}) must be a multiple of slot vector width ({width})"
        );
    }
    let read = out.flat::<EA, Const<1>>();
    let plane_vecs = comptime!(plane_value / width);
    let total_vecs = comptime!(total_value / width);
    let dv_vec_origin = dv_origin / width;
    let row_base = row * plane_value;
    let dst_base = slot * total_vecs + dv_vec_origin;
    let mut v = UNIT_POS_PLANE as usize;
    while v < plane_vecs {
        let mut packed = Vector::<EA, N>::empty();
        #[unroll]
        for i in 0..width {
            packed.insert(i, read.read(row_base + v * width + i).extract(0usize));
        }
        slot_out[dst_base + v] = packed;
        v += PLANE_DIM as usize;
    }

    if write_state && UNIT_POS_PLANE == 0 {
        write_partial_row_state::<EA>(max, sum, slot_max, slot_sum, row, slot);
    }
}

/// Write row `row`'s running max and sum into `slot` of `slot_max` and `slot_sum`.
///
/// # Assumptions
///
/// - Called by lane 0 of the plane with `row` and `slot` in bounds.
#[cube]
fn write_partial_row_state<EA: Float>(
    max: &Tile,
    sum: &Tile,
    slot_max: &mut [EA],
    slot_sum: &mut [EA],
    row: usize,
    slot: usize,
) {
    let (max, sum) = (max.flat::<EA, Const<1>>(), sum.flat::<EA, Const<1>>());
    slot_max[slot] = max.read(row).extract(0usize);
    slot_sum[slot] = sum.read(row).extract(0usize);
}

/// A stage's score as its plane keeps it between the two multiplications ([`ScoreHolder`]): the
/// plane's windows of the scores and the probabilities, or the score's accumulator fragments.
// A cube type lives while the kernel expands, a handle a variant: its size is never on a device.
#[allow(clippy::large_enum_variant)]
#[expect(
    dead_code,
    reason = "built only in its expanded form, by the plane's #[cube] code"
)]
#[derive(CubeType, Clone)]
pub enum StageScore {
    Window(Tile, Tile),
    Fragments(Tile),
}

#[cube]
impl StageScore {
    /// The score of one stage of `walk` for every plane, where `microkernel` keeps it: windows of
    /// shared memory, the scores at `EA` and the probabilities at `E`, or fragments at `EA` opened
    /// against the staged `query`, which hold no memory.
    pub fn open<EA: Float, E: Float>(
        walk: &Walk,
        query: &Tile,
        #[comptime] microkernel: PlaneFragmentDualContractMicrokernel,
    ) -> StageScore {
        match microkernel.score_holder_kind() {
            ScoreHolder::Window => StageScore::new_Window(
                Tile::scratch::<EA>(walk, comptime!(vec![G, Q, S]), StageStorage::STRIDED),
                Tile::scratch::<E>(walk, comptime!(vec![G, Q, S]), StageStorage::STRIDED),
            ),
            ScoreHolder::Fragments => {
                let define!(Score) = microkernel.read_elements().score;
                StageScore::new_Fragments(match microkernel.query_holder() {
                    LhsHolder::Stage => {
                        Tile::stage_accumulator::<EA>(walk, comptime!(vec![G, Q, S]), query)
                    }
                    LhsHolder::Registers => Tile::held_factor_accumulator::<EA, Score>(
                        walk,
                        comptime!(vec![G, Q, S]),
                        query,
                    ),
                })
            }
        }
    }

    /// What each stage contracts with the value: the probabilities' window, or the score's own
    /// fragments, cast in their registers.
    pub fn probabilities(&self) -> Tile {
        match self {
            StageScore::Window(_, probabilities) => probabilities.clone(),
            StageScore::Fragments(logits) => logits.clone(),
        }
    }

    /// The tile the scores are kept in: what the softmax state of its rows is taken in from.
    pub fn scores(&self) -> Tile {
        match self {
            StageScore::Window(scores, _) => scores.clone(),
            StageScore::Fragments(logits) => logits.clone(),
        }
    }

    /// `plane`'s part of the score.
    pub fn at(&self, plane: &Region) -> StageScore {
        match self {
            StageScore::Window(scores, probabilities) => {
                StageScore::new_Window(scores.at(plane), probabilities.at(plane))
            }
            StageScore::Fragments(logits) => StageScore::new_Fragments(logits.at(plane)),
        }
    }

    /// The fragments each plane holds of `query` in its registers, as this score's fragments
    /// contract them, unfilled ([`Tile::held_for`]).
    pub fn held_query(
        &self,
        query: &Tile,
        #[comptime] microkernel: PlaneFragmentDualContractMicrokernel,
    ) -> Tile {
        let define!(Score) = microkernel.read_elements().score;
        match self {
            StageScore::Fragments(logits) => query.held_for::<Score>(logits),
            StageScore::Window(_, _) => {
                unreachable!("a query is held in registers beside a score kept in fragments")
            }
        }
    }

    /// `sum`'s rows scaled by `factors`, the softmax state kept where this score is: one factor
    /// for every row of the plane where it is read through windows
    /// ([`DimensionSlices::mul_every_slice`](cubecl::tile::DimensionSlices::mul_every_slice)), one
    /// for each row a unit holds cells of where it is kept in fragments.
    pub fn rescale<EA: Float>(&self, sum: &Tile, factors: &Array<EA>) {
        match self {
            StageScore::Window(_, _) => sum.along(DV).mul_every_slice(factors),
            StageScore::Fragments(_) => sum.along(DV).mul(factors),
        }
    }

    /// The softmax state of `microkernel`'s rows of one plane, kept where the score is: every row
    /// of the window by every unit, or by each unit the rows it holds fragment cells of. It stores
    /// the probabilities under the scale of the element they are cast to
    /// ([`PlaneFragmentDualContractMicrokernel::probability_scale_exponent`]).
    pub fn softmax<EA: Float>(
        &self,
        #[comptime] microkernel: PlaneFragmentDualContractMicrokernel,
    ) -> OnlineSoftmax<EA> {
        let softmax = match self {
            StageScore::Window(_, _) => OnlineSoftmax::<EA>::new(microkernel.seq_q(), S),
            StageScore::Fragments(logits) => OnlineSoftmax::<EA>::along(logits, S),
        };
        softmax.with_probability_scale(microkernel.probability_scale_exponent())
    }

    /// One stage of one plane's rows: the scores of its keys, taken into the rows' softmax, and
    /// the probabilities contracted with its values into `sum`, the score kept where this one
    /// holds it.
    ///
    /// `stage` is the plane's region of the stage; this score, `sum`, `query`, `key`, `value` and
    /// `bias` are windowed to the plane, and the softmax reads the score under `key_scale`, the
    /// keys' scale ([`StagedCache::key_scale`]). `score_levels` is the score's own grid under the
    /// walker's planes ([`PlaneFragmentDualContractMicrokernel::score_levels`]), which a score read
    /// through windows is placed in.
    #[allow(clippy::too_many_arguments)]
    pub fn step<EA: Float, E: Float>(
        &self,
        stage: &Region,
        sum: &mut Tile,
        softmax: &mut OnlineSoftmax<EA>,
        query: &Tile,
        key: &Tile,
        key_scale: &Tile,
        value: &Tile,
        bias: &Tile,
        scale: EA,
        #[comptime] score_levels: Vec<Level>,
        #[comptime] fragments: FragmentLoads,
        #[comptime] score_product: PlaneFragmentMatmulMicrokernel,
        #[comptime] value_product: PlaneFragmentMatmulMicrokernel,
    ) {
        match self {
            StageScore::Window(scores, probabilities) => StageScore::window_step::<EA>(
                stage,
                sum,
                scores,
                &mut probabilities.clone(),
                softmax,
                query,
                key,
                key_scale,
                value,
                bias,
                scale,
                score_levels,
                fragments,
                value_product,
            ),
            StageScore::Fragments(logits) => StageScore::fragments_step::<EA, E>(
                stage,
                sum,
                logits,
                softmax,
                query,
                key,
                key_scale,
                value,
                bias,
                scale,
                fragments,
                score_product,
                value_product,
            ),
        }
    }
}

#[cube]
impl StageScore {
    /// [`ScoreHolder::Window`]: the score contracted on its own grid, `score_levels`, and drained
    /// into the plane's window, the softmax read there, and the probabilities cast into their
    /// window for the value's fragments to load. The plane meets on `sync_plane` between the score
    /// landing and the softmax reading it, and between the probabilities landing and the value's
    /// fragments reading them.
    #[allow(clippy::too_many_arguments)]
    pub fn window_step<EA: Float>(
        stage: &Region,
        sum: &mut Tile,
        scores: &Tile,
        probabilities: &mut Tile,
        softmax: &mut OnlineSoftmax<EA>,
        query: &Tile,
        key: &Tile,
        key_scale: &Tile,
        value: &Tile,
        bias: &Tile,
        scale: EA,
        #[comptime] score_levels: Vec<Level>,
        #[comptime] fragments: FragmentLoads,
        #[comptime] value_product: PlaneFragmentMatmulMicrokernel,
    ) {
        // The score's accumulator, placed on its own grid below the planes' level: the tile cuts
        // the plane's score into its calls and walks the head dim.
        // The query and the keys are windowed to the plane as the scores are: placed on the same
        // grid, their steps along the head dim are the tile's walk of the score's.
        let score_window = scores.with_levels(1usize, score_levels.clone());
        let query = query.with_levels(1usize, score_levels.clone());
        let key = key.with_levels(1usize, score_levels);
        let mut logits = score_window.accumulator::<EA>(&query, &key, Semiring::SumProd);
        logits.zero();
        logits.mma_loading(&query, &key, fragments);
        // The window on the score's grid is the plane's window of scores: drained at the depth
        // the accumulator sits.
        logits.drained_into(&score_window);

        // The score's cells were stored in the fragments' layout; the softmax reads them by rows.
        sync_plane();

        // The keys' scale multiplies the softmax's; the window holds the probabilities after it.
        let correction = softmax.step(&scores.mul(key_scale), bias, scale);
        probabilities.copy_cast_from(scores);

        // The probabilities land before the fragments load them.
        sync_plane();

        sum.along(DV).mul_every_slice(&correction);

        // A tile's clone is a handle to the same cells: the shared microkernel reads the
        // probabilities and adds into the sum through it.
        value_product.runtime().matmul(
            stage,
            &sum.clone(),
            &probabilities.clone(),
            value,
            None,
            MatmulOperands::AS_BOUND,
            fragments,
        );
    }

    /// [`ScoreHolder::Fragments`]: the score contracted into its fragments, the softmax read where
    /// the plane's units hold their cells, and the fragments, cast in their registers, contracted
    /// with the values, which read runs of them as each call's `A`. Nothing crosses the plane's
    /// units but the row reductions' shuffles, so the plane never meets.
    #[allow(clippy::too_many_arguments)]
    pub fn fragments_step<EA: Float, E: Float>(
        stage: &Region,
        sum: &mut Tile,
        logits: &Tile,
        softmax: &mut OnlineSoftmax<EA>,
        query: &Tile,
        key: &Tile,
        key_scale: &Tile,
        value: &Tile,
        bias: &Tile,
        scale: EA,
        #[comptime] fragments: FragmentLoads,
        #[comptime] score_product: PlaneFragmentMatmulMicrokernel,
        #[comptime] value_product: PlaneFragmentMatmulMicrokernel,
    ) {
        let mut logits = logits.clone();
        logits.reset();

        score_product.runtime().matmul(
            stage,
            &logits,
            query,
            key,
            comptime!(Some(DV)),
            MatmulOperands::AS_BOUND,
            fragments,
        );

        // The keys' scale multiplies the softmax's; the fragments hold the probabilities after it.
        let correction = softmax.step(&logits.mul(key_scale), bias, scale);
        sum.along(DV).mul(&correction);

        let probabilities = logits.cast::<E>();
        value_product.runtime().matmul(
            stage,
            &sum.clone(),
            &probabilities,
            value,
            comptime!(None),
            MatmulOperands::AS_BOUND,
            fragments,
        );
    }
}

/// `query` as the planes below `walk` take it before any key, which it spans none of: staged once
/// for them as `storage`, or left where it lies for each to hold its part of in registers
/// ([`LhsHolder`]). What is staged lands by the owner's next barrier.
#[cube]
pub fn query_for_planes(
    query: &Tile,
    walk: &Walk,
    #[comptime] microkernel: PlaneFragmentDualContractMicrokernel,
    #[comptime] storage: StageStorage,
) -> Tile {
    match microkernel.query_holder() {
        LhsHolder::Stage => {
            let mut staged =
                query.stage_for(walk, storage, comptime!(Some(microkernel.decoded_query())));
            staged.copy_from(query);
            staged
        }
        LhsHolder::Registers => query.clone(),
    }
}
