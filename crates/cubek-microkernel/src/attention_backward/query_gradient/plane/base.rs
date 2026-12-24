use crate::attention::plane::ScoreHolder;
use crate::attention::{DV, G, Q, S, StepRange};
use crate::attention_backward::base::{
    HeldProduct, ProductBinder, ScoreFragments, ScoreHolding, ScoreWindows,
};
use crate::attention_backward::query_gradient::plane::PlaneQueryGradientMicrokernelSettings;
use crate::attention_backward::{AttentionBackwardOperand, AttentionBackwardWorkItem};
use crate::matmul::plane::{
    PlaneFragmentGrid, PlaneFragmentMatmulMicrokernel, PlaneFragmentMatmulMicrokernelSettings,
};
use cubecl::tile::launch::{Decline, Vectorization};
use cubecl::tile::stage::{FragmentLoads, Pipelining};
use cubecl::tile::{Dimension, FragmentSource, Level, Levels, Region, Tile};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};
use cubek_std::Hardware;
use cubek_std::microkernel::{CubePlanes, KernelEstimate, Microkernel};

mod microkernel;

/// The queries of one head a plane owns: their dot product of the output with its gradient,
/// then, a stage of keys at a time, their scores in the plane's window, the probabilities read
/// back there from each query's logsumexp, the gradient against them in another window, the
/// gradient against the scores cast for the fragments to load, and the query's gradient in
/// fragments held across the walk.
///
/// Its three multiplications are the shared plane fragment microkernel's, each on the instruction
/// the tile picks for the plane's tile of it, which it cuts into calls and walks:
/// the score, `query · keyᵀ`, its queries by the stage's keys walking the head dim; the gradient
/// against the probabilities, `out_gradient · valueᵀ`, the same grid walking the value dim; and the
/// query's gradient, `score_gradient · key`, its queries by the head dim walking the stage's keys.
/// The first two are contracted on their own grids into the windows; the third is the walk's.
/// Each of the plane's products states its tile in elements, which the tile cuts into its
/// instruction's calls.
///
/// # Assumptions
///
/// - The device lowers `sync_plane` to a barrier scoped to the plane, meeting only the plane's own
///   units: a cube's planes may reach different counts of them.
/// - A function taking a work item reads the one [`candidates`](Microkernel::candidates) built it
///   for.
///
/// # Guarantees
///
/// - [`query_gradient`](Self::query_gradient) writes the dot products and the query's gradient
///   whole, never adding into what the tiles held.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneQueryGradientMicrokernel {
    /// The score's fragments: its queries by a stage's keys, walking the whole head dim.
    #[cube(comptime)]
    score: PlaneFragmentMatmulMicrokernel,
    /// The fragments of the gradient against the probabilities: the score's grid, walking the
    /// whole value dim.
    #[cube(comptime)]
    score_gradient: PlaneFragmentMatmulMicrokernel,
    /// The query gradient's fragments: its queries by the whole head dim, walking a stage's keys.
    #[cube(comptime)]
    query_gradient: PlaneFragmentMatmulMicrokernel,
    /// Where it keeps the score, and what the query gradient's sum bounces through.
    #[cube(comptime)]
    holding: ScoreHolding,
}

#[cube]
impl PlaneQueryGradientMicrokernel {
    /// One plane's queries of one head, over `steps` of the queries' walk through `S`, the
    /// probabilities read back from each query's `logsumexp`. Run by one plane, whose units all
    /// call it together, and which reads every input tile.
    ///
    /// The plane stages its query and the output's gradient once, as its own copies, and its keys
    /// and values a stage at a time, as many stages in flight as `pipelining` says. Its scores,
    /// its gradient against the probabilities and that gradient cast to `ES` lie in windows of
    /// its own. `planes` is how many planes along the queries share the cube, which its own grids
    /// are placed under.
    ///
    /// # Assumptions
    ///
    /// - `queries` is the plane's region of a partitioning holding [`tiling`](Self::tiling)
    ///   below its planes, `steps.first_step + steps.step_count <= queries.walk().total()`, and
    ///   every tile is windowed to it.
    /// - `bias` holds the masking at each score's own coordinates, and a key past the edge reads
    ///   zero and is masked there.
    ///
    /// # Guarantees
    ///
    /// - `delta` holds each query's `Σ_dv out_gradient · out`, written before the walk.
    /// - `query_gradient` holds `scale · Σ_s probabilities ⊙ (out_gradient · valueᵀ − delta) · key`,
    ///   summed in `EA`.
    /// - It meets on plane barriers only, never the cube's.
    #[allow(clippy::too_many_arguments)]
    pub fn query_gradient<EA: Float, ES: Float>(
        &self,
        queries: &Region,
        query_gradient: &Tile,
        delta: &Tile,
        query: &Tile,
        key: &Tile,
        value: &Tile,
        out: &Tile,
        out_gradient: &Tile,
        logsumexp: &Tile,
        bias: &Tile,
        steps: StepRange,
        scale: EA,
        #[comptime] pipelining: Pipelining,
        #[comptime] planes: usize,
    ) {
        microkernel::plane_query_gradient::<EA, ES>(
            queries,
            query_gradient,
            delta,
            query,
            key,
            value,
            out,
            out_gradient,
            logsumexp,
            bias,
            steps,
            scale,
            comptime!(PlaneQueryGradientMicrokernel {
                score: self.score,
                score_gradient: self.score_gradient,
                query_gradient: self.query_gradient,
                holding: self.holding,
            }),
            pipelining,
            planes,
        )
    }
}

impl PlaneQueryGradientMicrokernel {
    /// The levels inside one plane's queries, which a routine states the rest of the partitioning
    /// around: a stage of keys, the query gradient's tiling of its fragments of queries by the head
    /// dim and the steps of the stage's keys, each spanning the value dim whole, walked through all
    /// of `S`.
    pub fn tiling(&self) -> Levels {
        self.step_tiling().walk_every(&[S])
    }

    /// The levels inside one stage of one plane's queries: the query gradient's tiling of its
    /// fragments, one head, the value dim whole. A cube places its planes above them.
    pub fn step_tiling(&self) -> Levels {
        step_tiling(self.query_gradient, self.score_gradient)
    }

    /// Queries one plane owns, of one head.
    pub fn seq_q(&self) -> usize {
        self.query_gradient.tile_extent(Q)
    }

    /// Keys one stage holds.
    pub fn seq_kv(&self) -> usize {
        self.query_gradient.tile_extent(S)
    }

    /// Where a plane keeps a step's score and the gradient against its probabilities.
    pub fn holder(&self) -> ScoreHolder {
        self.holding.holder
    }

    /// Bytes of shared memory one plane holds beside its stages: its staged query and output
    /// gradient, and what it walks with ([`walk_bytes`](Self::walk_bytes)).
    pub fn window_bytes(&self, item: &AttentionBackwardWorkItem) -> usize {
        window_bytes(self, item)
    }

    /// Bytes of shared memory one plane holds while it walks, wherever its query lies: its windows
    /// of the scores, of the gradient against the probabilities and of that gradient cast for the
    /// fragments, and the fragments the query gradient's scale bounces through at once.
    pub fn walk_bytes(&self, item: &AttentionBackwardWorkItem) -> usize {
        walk_bytes(self, item)
    }
}

#[cube]
impl PlaneQueryGradientMicrokernel {
    /// The sum every stage's query gradient adds into, at `EA`, opened at zero on
    /// `query_gradient` against what each stage contracts with the keys, `gradient`
    /// ([`ScoreWindows::cast_box`]), with the scratch its scale bounces through.
    pub(crate) fn open_sum<EA: Float>(
        &self,
        query_gradient: &Tile,
        gradient: &Tile,
        key: &Tile,
    ) -> Tile {
        microkernel::open_sum::<EA>(
            query_gradient,
            gradient,
            key,
            comptime!(self.holding.scratch),
        )
    }

    /// One stage of one plane's queries: their scores against the stage's keys, the
    /// probabilities read back from `logsumexp`, the gradient against them from the stage's
    /// values, the gradient against the scores from `delta`, and its product with the keys added
    /// into `sum`; through `windows` where it reads the score through them.
    ///
    /// `stage` is the plane's region of the stage; every tile is windowed to the plane. The levels
    /// are each window's own grid under the walker's planes, which a window is placed in.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step<EA: Float, ES: Float>(
        &self,
        stage: &Region,
        sum: &Tile,
        windows: &ComptimeOption<ScoreWindows>,
        query: &Tile,
        out_gradient: &Tile,
        key: &Tile,
        value: &Tile,
        bias: &Tile,
        logsumexp: &Tile,
        delta: &Tile,
        scale: EA,
        #[comptime] score_levels: Vec<Level>,
        #[comptime] score_gradient_levels: Vec<Level>,
        #[comptime] fragments: FragmentLoads,
    ) {
        microkernel::step::<EA, ES>(
            stage,
            sum,
            windows,
            query,
            out_gradient,
            key,
            value,
            bias,
            logsumexp,
            delta,
            scale,
            comptime!(PlaneQueryGradientMicrokernel {
                score: self.score,
                score_gradient: self.score_gradient,
                query_gradient: self.query_gradient,
                holding: self.holding,
            }),
            score_levels,
            score_gradient_levels,
            fragments,
        )
    }
}

impl PlaneQueryGradientMicrokernel {
    /// The score's grid below the walker's level of planes, `planes` its counts
    /// (`tile_levels`).
    pub(crate) fn score_levels(&self, planes: &[(Dimension, usize)]) -> Vec<Level> {
        self.score.tile_levels(planes)
    }

    /// The grid of the gradient against the probabilities below the walker's level of planes.
    pub(crate) fn score_gradient_levels(&self, planes: &[(Dimension, usize)]) -> Vec<Level> {
        self.score_gradient.tile_levels(planes)
    }

    /// The staged storage its stages lie in ([`ScoreWindows::stage_storage`]).
    pub(crate) fn stage_storage(&self) -> cubecl::tile::StageStorage {
        ScoreWindows::stage_storage(self.holding.holder, self.score)
    }
}

impl PlaneQueryGradientMicrokernel {
    /// The plane over the tile's picks for its three products, `settings` counting the device's
    /// matrix unit ([`candidates`](Microkernel::candidates)). `None` where the tile picks no
    /// instruction for one of them, or where the settings' scratch changes nothing on the query
    /// gradient's instruction ([`ScoreHolding::keeping`]).
    fn picked(
        hw: &Hardware,
        item: &AttentionBackwardWorkItem,
        settings: PlaneQueryGradientMicrokernelSettings,
    ) -> Option<Self> {
        let grid = PlaneFragmentMatmulMicrokernelSettings {
            along_m: settings.seq_q,
            along_n: settings.seq_kv,
            ..PlaneFragmentMatmulMicrokernelSettings::DEFAULT
        };
        let (score_item, gradient_item) = (item.score(Q), item.score_gradient(Q));
        let query_item = item.query_gradient(item.element);
        let (head, value) = (item.head_dim, item.val_dim);
        let [queries, keys] = PlaneFragmentGrid::from(grid).unit_tile(hw, &score_item)?;
        let (score_tile, gradient_tile) = ([queries, keys, head], [queries, keys, value]);
        let query_tile = [queries, head, keys];
        let holder = settings.score;
        let score = holder.sum_plane(hw, &score_item, grid, score_tile)?;
        let score_gradient = holder.sum_plane(hw, &gradient_item, grid, gradient_tile)?;
        let query_gradient = holder.reader_plane(
            hw,
            &score_gradient,
            &query_item,
            FragmentSource::Values(query_item.elements.rhs),
            grid,
            query_tile,
        )?;
        Some(Self {
            holding: ScoreHolding::new(holder, settings.scratch, &query_gradient)
                .keeping(settings.scratch)?,
            score,
            score_gradient,
            query_gradient,
        })
    }
}

/// Its instruction and fragments.
impl core::fmt::Display for PlaneQueryGradientMicrokernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let fragments = ScoreFragments {
            score: self.score,
            holding: self.holding,
        };
        write!(f, "{fragments}")
    }
}

impl Microkernel for PlaneQueryGradientMicrokernel {
    type WorkItem = AttentionBackwardWorkItem;
    type Settings = PlaneQueryGradientMicrokernelSettings;
    type Operand = AttentionBackwardOperand;
    type CubeSpace = ();

    const DECLINE: &'static str = "the plane backward microkernel runs on a cmma instruction, or \
         a manual mma of 16-bit operands whose accumulator the device reads as its A, of the \
         operands' element summing in f32, whose k divides the head and value dims and a stage's \
         keys and whose n divides the head dim, on a device that commits to one plane width, its \
         scratch bouncing the sum through shared memory only where the instruction drains so";

    fn refusal(
        hw: &Hardware,
        item: &AttentionBackwardWorkItem,
        settings: &Self::Settings,
    ) -> Decline {
        let offered = hw.offers_instruction_for(item.element, item.element, item.sum);
        Self::matrix_refusal(hw, settings, offered)
    }

    /// Its listed settings ([`PlaneQueryGradientMicrokernelSettings::LISTED`]).
    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        Self::Settings::LISTED.into()
    }

    /// An item with a head and a value dim.
    fn admits(item: &AttentionBackwardWorkItem) -> Result<(), Decline> {
        item.dims().map(|_| ())
    }

    /// The tile's picks for the plane's three products, held where the settings say: the score,
    /// its queries by a stage's keys by the whole head dim; the gradient against the
    /// probabilities, the same queries and keys by the whole value dim; the query's gradient, its
    /// queries by the whole head dim, contracting the stage's keys. The queries and keys are the
    /// settings' counts of the device's matrix unit. Each is asked of the tile with the sources its
    /// kernel opens the sum on: in windows, two drained sums and a third of the gradient's cast
    /// window; held, two sums contracted again, the query's gradient reading runs of the score
    /// gradient's cells. None where the tile picks no instruction for one of them.
    fn candidates(
        hw: &Hardware,
        item: &AttentionBackwardWorkItem,
        settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        Self::picked(hw, item, *settings).into_iter()
    }

    /// Each multiplication's own, on the operands it binds, and its sum's drain into the query's
    /// gradient as it binds it. The dot product reads the output and its
    /// gradient a line of each at a time; the logsumexp and the dot products are read a value a
    /// query.
    fn vectorize(&self, _: &(), vectorization: &mut Vectorization<AttentionBackwardOperand>) {
        let products =
            ProductBinder::owned_by_queries(self.score, self.score_gradient, self.query_gradient);
        vectorize(&products, vectorization);
    }

    /// The plane's units hold the three products' fragments at once: each one's registers, from
    /// the shared plane microkernel's count. Its stages are its routine's to count.
    fn estimate(
        &self,
        item: &AttentionBackwardWorkItem,
        _: &(),
        planes: CubePlanes,
        estimate: &mut KernelEstimate,
    ) {
        let held = HeldProduct::owned_by_queries(
            item,
            item.element,
            self.score,
            self.score_gradient,
            self.query_gradient,
        );
        estimate.work = HeldProduct::plane_work(&held, planes.width);
    }
}

/// [`PlaneQueryGradientMicrokernel::window_bytes`]: its staged query and output gradient, and what
/// it walks with.
fn window_bytes(plane: &PlaneQueryGradientMicrokernel, item: &AttentionBackwardWorkItem) -> usize {
    plane.seq_q() * item.staged_row_bytes() + plane.walk_bytes(item)
}

/// [`PlaneQueryGradientMicrokernel::walk_bytes`]: the windows over a step held as its holding
/// says, and what the query gradient's sum bounces through at once.
fn walk_bytes(plane: &PlaneQueryGradientMicrokernel, item: &AttentionBackwardWorkItem) -> usize {
    let product = item.query_gradient(item.element);
    let bounced = plane
        .query_gradient
        .scratch_bytes(&product, plane.holding.scratch);
    let cells = plane.seq_q() * plane.seq_kv();
    plane.holding.window_bytes(cells, item) + bounced
}

/// [`PlaneQueryGradientMicrokernel::vectorize`]: the query gradient's drain, each of its
/// `products`' own, and the query's rows.
fn vectorize(
    products: &[ProductBinder<PlaneFragmentMatmulMicrokernel>; 3],
    vectorization: &mut Vectorization<AttentionBackwardOperand>,
) {
    let [_, _, query_gradient] = products;
    query_gradient.bind_drain(vectorization);
    for product in products {
        product.bind(vectorization);
    }
    vectorization.restate(AttentionBackwardOperand::query_rows(), Some);
}

/// The query gradient's tiling of its fragments, one head, the value dim the score gradient's
/// tile spans.
fn step_tiling(
    query_gradient: PlaneFragmentMatmulMicrokernel,
    score_gradient: PlaneFragmentMatmulMicrokernel,
) -> Levels {
    query_gradient.tiling_holding(&[(G, 1), (DV, score_gradient.tile_extent(DV))])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attention_backward::ATTENTION_BACKWARD_NO_DIMS;
    use cubecl::features::MmaConfig;
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::Scratch;
    use cubek_std::devices;

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);

    /// `f16` summed in `f32`, `m × n × k`.
    fn shape((m, n, k): (u32, u32, u32)) -> MmaConfig {
        MmaConfig {
            a_type: F16,
            b_type: F16,
            cd_type: F32,
            m,
            n,
            k,
        }
    }

    /// An H100 offering the fragment API's three `f16` shapes and the manual `16 × 8 × 16`.
    fn nvidia() -> Hardware {
        let hw = devices::offering_cmma(
            devices::bare_h100(),
            [(16, 16, 16), (32, 8, 16), (8, 32, 16)].map(shape),
        );
        devices::offering_mma(hw, [shape((16, 8, 16))])
    }

    /// An M2 offering `8 × 8 × 8` through both transports, on a target whose accumulator is not the
    /// next product's `A`.
    fn m2() -> Hardware {
        let eight = shape((8, 8, 8));
        let hw = devices::without_matrix_unit(devices::m2_pro());
        devices::offering_mma(devices::offering_cmma(hw, [eight]), [eight])
    }

    fn item() -> AttentionBackwardWorkItem {
        AttentionBackwardWorkItem {
            element: F16,
            sum: F32,
            group: 1,
            head_dim: 64,
            val_dim: 64,
        }
    }

    /// On NVIDIA every setting the plane lists short of a whole grid finds the tile's picks, the
    /// held ones keeping the gradient against the probabilities in its registers; on an M2, whose
    /// one `8 × 8 × 8` both transports offer, the plane reads its sums through windows only, its
    /// whole grid included.
    #[test]
    fn the_held_planes_run_where_a_sum_stays_in_its_registers() {
        let (nvidia, m2) = (nvidia(), m2());
        let listed = PlaneQueryGradientMicrokernelSettings::LISTED;
        let short_of_whole_grid = |settings: &&PlaneQueryGradientMicrokernelSettings| {
            settings.scratch != Scratch::WholeGrid
        };
        for settings in listed.iter().filter(short_of_whole_grid) {
            let on_nvidia =
                PlaneQueryGradientMicrokernel::candidates(&nvidia, &item(), settings).count();
            assert_ne!(on_nvidia, 0, "{settings} on NVIDIA finds no plane");
        }
        for settings in &listed {
            let held = settings.score == ScoreHolder::Fragments;
            let on_m2 = PlaneQueryGradientMicrokernel::candidates(&m2, &item(), settings).count();
            assert_eq!(on_m2 == 0, held, "{settings} on an M2");
        }
    }

    /// The listed whole grid declines on NVIDIA, whose query gradient there drains on an
    /// instruction that bounces nothing: its units scale their own cells, so the setting would
    /// race the one-tile one for the same kernel.
    #[test]
    fn the_listed_whole_grid_declines_where_the_sum_bounces_nothing() {
        let settings = PlaneQueryGradientMicrokernelSettings::DEFAULT.whole_grid();
        assert!(PlaneQueryGradientMicrokernelSettings::LISTED.contains(&settings));
        assert_eq!(
            PlaneQueryGradientMicrokernel::candidates(&nvidia(), &item(), &settings).count(),
            0
        );
    }

    /// An item with no head or no value dim declines on its cause.
    #[test]
    fn an_empty_dim_declines() {
        let settings = PlaneQueryGradientMicrokernelSettings::DEFAULT;
        for (head_dim, val_dim) in [(0, 64), (64, 0)] {
            let item = AttentionBackwardWorkItem {
                head_dim,
                val_dim,
                ..item()
            };
            let best = PlaneQueryGradientMicrokernel::best(&nvidia(), &item, &settings);
            assert_eq!(
                best,
                Err(ATTENTION_BACKWARD_NO_DIMS),
                "{head_dim}x{val_dim}"
            );
        }
    }

    /// No plane runs on a device without a matrix instruction or a plane width.
    #[test]
    fn a_device_lacking_every_feature_runs_none() {
        let hw = devices::lacking_every_feature(nvidia());
        for settings in PlaneQueryGradientMicrokernel::settings(&hw) {
            assert_eq!(
                PlaneQueryGradientMicrokernel::candidates(&hw, &item(), &settings).count(),
                0,
                "{settings}"
            );
        }
    }
}
