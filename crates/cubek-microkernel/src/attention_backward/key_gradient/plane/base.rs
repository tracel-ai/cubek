use crate::attention::plane::ScoreHolder;
use crate::attention::{D, DV, G, Q, S, StepRange};
use crate::attention_backward::base::{
    HeldProduct, ProductBinder, ScoreFragments, ScoreHolding, ScoreWindows,
};
use crate::attention_backward::key_gradient::plane::PlaneKeyGradientMicrokernelSettings;
use crate::attention_backward::key_gradient::sums::KeyGradientSums;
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

/// The keys of one key head a plane owns: for each head of the group, a stage of queries at a
/// time, their scores keys first in the plane's window, the probabilities read back there from
/// each query's logsumexp and cast for the fragments to load, the gradient against them in another
/// window, cast in turn; the values' and the keys' gradients in fragments held across every stage
/// of every head.
///
/// Its four multiplications are the shared plane fragment microkernel's, each on the instruction
/// the tile picks for the plane's tile of it, which it cuts into calls and walks:
/// the score, `key · queryᵀ`, its keys by the stage's queries walking the head dim; the gradient
/// against the probabilities, `value · out_gradientᵀ`, the same grid walking the value dim; the
/// values' gradient, `probabilities · out_gradient`, its keys by the value dim walking the stage's
/// queries; and the keys' gradient, `score_gradient · query`, its keys by the head dim walking
/// them. The keys' gradient is the walk's; the other three are contracted on their own grids.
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
/// - [`key_gradient`](Self::key_gradient) writes both gradients whole, never adding into what
///   the tiles held.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneKeyGradientMicrokernel {
    /// The score's fragments: its keys by a stage's queries, walking the whole head dim.
    #[cube(comptime)]
    score: PlaneFragmentMatmulMicrokernel,
    /// The fragments of the gradient against the probabilities: the score's grid, walking the
    /// whole value dim.
    #[cube(comptime)]
    score_gradient: PlaneFragmentMatmulMicrokernel,
    /// The values' gradient's fragments: its keys by the whole value dim, walking a stage's
    /// queries.
    #[cube(comptime)]
    value_gradient: PlaneFragmentMatmulMicrokernel,
    /// The keys' gradient's fragments: its keys by the whole head dim, walking a stage's queries.
    #[cube(comptime)]
    key_gradient: PlaneFragmentMatmulMicrokernel,
    /// Where it keeps the score, and what the gradients' sums bounce through.
    #[cube(comptime)]
    holding: ScoreHolding,
}

#[cube]
impl PlaneKeyGradientMicrokernel {
    /// One plane's keys of one key head, the scores held keys first, the probabilities read back
    /// from each query's `logsumexp`. Each head of the group walks `steps` of its queries: queries
    /// outside `steps` see none of the plane's keys. Run by one plane, whose units all call it
    /// together, and which reads every input tile.
    ///
    /// The plane stages its keys and values once, as its own copies, and each head's queries and
    /// output gradient a stage at a time, as many stages in flight as `pipelining` says. Its
    /// scores, its gradient against the probabilities and either cast to `ES` lie in windows of
    /// its own. `planes` is how many planes along the keys share the cube, which its own grids are
    /// placed under.
    ///
    /// # Assumptions
    ///
    /// - `keys` is the plane's region of a partitioning holding [`tiling`](Self::tiling) below
    ///   its planes, and every tile is windowed to it.
    /// - `bias` holds the masking at each score's own coordinates, and a query past the edge
    ///   reads zero and is masked there.
    /// - `keys.walk().total() > 0` and
    ///   `steps.first_step + steps.step_count <= keys.walk().region(0).walk().total()`.
    ///
    /// # Guarantees
    ///
    /// - `value_gradient` holds `Σ_{g, q} probabilities · out_gradient`, and `key_gradient`
    ///   holds `scale · Σ_{g, q} probabilities ⊙ (value · out_gradientᵀ − delta) · query`, both
    ///   summed in `EA`.
    /// - It meets on plane barriers only, never the cube's.
    #[allow(clippy::too_many_arguments)]
    pub fn key_gradient<EA: Float, ES: Float>(
        &self,
        keys: &Region,
        key_gradient: &Tile,
        value_gradient: &Tile,
        query: &Tile,
        key: &Tile,
        value: &Tile,
        out_gradient: &Tile,
        logsumexp: &Tile,
        delta: &Tile,
        bias: &Tile,
        steps: StepRange,
        scale: EA,
        #[comptime] pipelining: Pipelining,
        #[comptime] planes: usize,
    ) {
        microkernel::plane_key_gradient::<EA, ES>(
            keys,
            key_gradient,
            value_gradient,
            query,
            key,
            value,
            out_gradient,
            logsumexp,
            delta,
            bias,
            steps,
            scale,
            comptime!(PlaneKeyGradientMicrokernel {
                score: self.score,
                score_gradient: self.score_gradient,
                value_gradient: self.value_gradient,
                key_gradient: self.key_gradient,
                holding: self.holding,
            }),
            pipelining,
            planes,
        )
    }
}

impl PlaneKeyGradientMicrokernel {
    /// The levels inside one plane's keys, which a routine states the rest of the partitioning
    /// around: a stage of queries of one head, one grid of fragments of both gradients, its keys
    /// by the head dim and the value dim and the steps of the stage's queries, each gradient
    /// walking its own of them and holding the other's; walked through all of `Q`, and that walk
    /// through every head of the group.
    pub fn tiling(&self) -> Levels {
        tiling(self)
    }

    /// The levels inside one stage of one plane's keys: the plane's tile of both gradients, its
    /// keys by one head's queries by the head and value dims whole, which the tile cuts into each
    /// product's calls and walks. The shared microkernel steps the level below a stage, so the
    /// tile states one step there, and each product is one call a stage. A cube places its planes
    /// above them.
    pub fn step_tiling(&self) -> Levels {
        step_tiling(self.key_gradient, self.value_gradient)
    }

    /// Keys one plane owns, of one key head.
    pub fn seq_kv(&self) -> usize {
        self.key_gradient.tile_extent(S)
    }

    /// Queries one stage holds.
    pub fn seq_q(&self) -> usize {
        self.key_gradient.tile_extent(Q)
    }

    /// Where a plane keeps a step's score and the gradient against its probabilities.
    pub fn holder(&self) -> ScoreHolder {
        self.holding.holder
    }

    /// Bytes of shared memory one plane holds beside its stages: its staged keys and values, and
    /// what it walks with ([`walk_bytes`](Self::walk_bytes)).
    pub fn window_bytes(&self, item: &AttentionBackwardWorkItem) -> usize {
        window_bytes(self, item)
    }

    /// Bytes of shared memory one plane holds while it walks, wherever its keys lie: its windows
    /// of the scores and of the gradient against the probabilities, the window either is cast into
    /// for the fragments, and the fragments the two gradients bounce through at once.
    pub fn walk_bytes(&self, item: &AttentionBackwardWorkItem) -> usize {
        walk_bytes(self, item)
    }
}

#[cube]
impl PlaneKeyGradientMicrokernel {
    /// The sums every stage's gradients add into, opened at zero on the gradients against a
    /// step's `scores` and the query and output gradient of one head, each with the scratch its
    /// scale bounces through.
    pub(crate) fn open_sums<EA: Float>(
        &self,
        key_gradient: &Tile,
        value_gradient: &Tile,
        scores: &Tile,
        query: &Tile,
        out_gradient: &Tile,
    ) -> KeyGradientSums {
        KeyGradientSums::open::<EA>(
            key_gradient,
            value_gradient,
            scores,
            query,
            out_gradient,
            comptime!(self.holding.scratch),
        )
    }

    /// One stage of one plane's keys: their scores against the stage's queries, keys first, the
    /// probabilities read back from `logsumexp` and their product with the output's gradient added
    /// into the values' sum, then the gradient against them from the output's gradient, the
    /// gradient against the scores from `delta`, and its product with the queries added into the
    /// keys' sum; through `windows` where it reads the score through them. A score held in
    /// fragments leaves its gradient cast in `left` where a share of the query's gradient gives
    /// one.
    ///
    /// `stage` is the plane's region of the stage; every tile is windowed to the plane. The levels
    /// are each window's own grid under the walker's planes, which a window is placed in.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step<EA: Float, ES: Float>(
        &self,
        stage: &Region,
        sums: &KeyGradientSums,
        windows: &ComptimeOption<ScoreWindows>,
        left: &ComptimeOption<Tile>,
        key: &Tile,
        value: &Tile,
        query: &Tile,
        out_gradient: &Tile,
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
            sums,
            windows,
            left,
            key,
            value,
            query,
            out_gradient,
            bias,
            logsumexp,
            delta,
            scale,
            comptime!(PlaneKeyGradientMicrokernel {
                score: self.score,
                score_gradient: self.score_gradient,
                value_gradient: self.value_gradient,
                key_gradient: self.key_gradient,
                holding: self.holding,
            }),
            score_levels,
            score_gradient_levels,
            fragments,
        )
    }

    /// The keys' sum `key_sum` scaled and drained into `key_gradient`, and the values' sum
    /// `value_sum` into `value_gradient`, all windowed to one plane's keys.
    pub(crate) fn store<EA: Float>(
        &self,
        key_sum: &Tile,
        value_sum: &Tile,
        key_gradient: &Tile,
        value_gradient: &Tile,
        scale: EA,
    ) {
        microkernel::store::<EA>(
            key_sum,
            value_sum,
            key_gradient,
            value_gradient,
            scale,
            comptime!(self.key_gradient.tile_extent(S)),
        )
    }
}

impl PlaneKeyGradientMicrokernel {
    /// The score's fragments, whose instruction a share of the query's gradient runs on.
    pub(crate) fn score(&self) -> PlaneFragmentMatmulMicrokernel {
        self.score
    }

    /// The score's grid below the walker's level of planes, `planes` its counts.
    pub(crate) fn score_levels(&self, planes: &[(Dimension, usize)]) -> Vec<Level> {
        self.score.tile_levels(planes)
    }

    /// The grid of the gradient against the probabilities below the walker's level of planes.
    pub(crate) fn score_gradient_levels(&self, planes: &[(Dimension, usize)]) -> Vec<Level> {
        self.score_gradient.tile_levels(planes)
    }

    /// Where it holds the score, and what its sums bounce through.
    pub(crate) fn holding(&self) -> ScoreHolding {
        self.holding
    }

    /// The plane over the tile's picks for its four products, `settings` counting the device's
    /// matrix unit ([`candidates`](Microkernel::candidates)), its sums' scratch resolved on the
    /// keys' gradient's instruction ([`ScoreHolding::new`]) but kept even where it changes
    /// nothing there: a share of the query's gradient beside the plane may still bounce it.
    /// `None` where the tile picks no instruction for one of them.
    pub(crate) fn picked(
        hw: &Hardware,
        item: &AttentionBackwardWorkItem,
        settings: PlaneKeyGradientMicrokernelSettings,
    ) -> Option<Self> {
        let grid = PlaneFragmentMatmulMicrokernelSettings {
            along_m: settings.seq_kv,
            along_n: settings.seq_q,
            ..PlaneFragmentMatmulMicrokernelSettings::DEFAULT
        };
        let (score_item, gradient_item) = (item.score(S), item.score_gradient(S));
        let value_item = item.value_gradient(item.element);
        let key_item = item.key_gradient(item.element);
        let (head, value) = (item.head_dim, item.val_dim);
        let [keys, queries] = PlaneFragmentGrid::from(grid).unit_tile(hw, &score_item)?;
        let (score_tile, gradient_tile) = ([keys, queries, head], [keys, queries, value]);
        let (value_tile, key_tile) = ([keys, value, queries], [keys, head, queries]);
        let holder = settings.score;
        let score = holder.sum_plane(hw, &score_item, grid, score_tile)?;
        let score_gradient = holder.sum_plane(hw, &gradient_item, grid, gradient_tile)?;
        let reader = |kept, item: &crate::matmul::MatmulWorkItem, tile| {
            let values = FragmentSource::Values(item.elements.rhs);
            holder.reader_plane(hw, kept, item, values, grid, tile)
        };
        let value_gradient = reader(&score, &value_item, value_tile)?;
        let key_gradient = reader(&score_gradient, &key_item, key_tile)?;
        Some(Self {
            holding: ScoreHolding::new(holder, settings.scratch, &key_gradient),
            score,
            score_gradient,
            value_gradient,
            key_gradient,
        })
    }
}

/// Its instruction and fragments.
impl core::fmt::Display for PlaneKeyGradientMicrokernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let fragments = ScoreFragments {
            score: self.score,
            holding: self.holding,
        };
        write!(f, "{fragments}")
    }
}

impl Microkernel for PlaneKeyGradientMicrokernel {
    type WorkItem = AttentionBackwardWorkItem;
    type Settings = PlaneKeyGradientMicrokernelSettings;
    type Operand = AttentionBackwardOperand;
    type CubeSpace = ();

    const DECLINE: &'static str = "the plane backward microkernel runs on a cmma instruction, or \
         a manual mma of 16-bit operands whose accumulator the device reads as its A, of the \
         operands' element summing in f32, whose k divides the head and value dims and a stage's \
         queries and whose n divides the head and value dims, on a device that commits to one \
         plane width, its scratch bouncing the sums through shared memory only where the \
         instruction drains so";

    fn refusal(
        hw: &Hardware,
        item: &AttentionBackwardWorkItem,
        settings: &Self::Settings,
    ) -> Decline {
        let offered = hw.offers_instruction_for(item.element, item.element, item.sum);
        Self::matrix_refusal(hw, settings, offered)
    }

    /// Its listed settings ([`PlaneKeyGradientMicrokernelSettings::LISTED`]).
    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        Self::Settings::LISTED.into()
    }

    /// An item with a head and a value dim.
    fn admits(item: &AttentionBackwardWorkItem) -> Result<(), Decline> {
        item.dims().map(|_| ())
    }

    /// The tile's picks for the plane's four products, held where the settings say: the score,
    /// its keys by a stage's queries by the whole head dim; the gradient against the
    /// probabilities, the same keys and queries by the whole value dim; the values' gradient and
    /// the keys' gradient, its keys by the whole value and head dims, contracting the stage's
    /// queries, reading the probabilities and the score's gradient. The keys and queries are the
    /// settings' counts of the device's matrix unit. Each is asked of the tile with the sources its
    /// kernel opens the sum on: in windows, two drained sums and two of their cast windows; held,
    /// two sums contracted again, each gradient reading runs of its sum's cells. None where the
    /// tile picks no instruction for one of them, or where the settings ask a whole grid of sums
    /// that bounce nothing.
    fn candidates(
        hw: &Hardware,
        item: &AttentionBackwardWorkItem,
        settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        Self::picked(hw, item, *settings)
            .and_then(|plane| plane.holding.keeping(settings.scratch).map(|_| plane))
            .into_iter()
    }

    /// Each multiplication's own, on the operands it binds, and each gradient's sum's drain
    /// as each binds it. The logsumexp and the dot products are read a
    /// value a query.
    fn vectorize(&self, _: &(), vectorization: &mut Vectorization<AttentionBackwardOperand>) {
        let products = ProductBinder::owned_by_keys(
            self.score,
            self.score_gradient,
            self.value_gradient,
            self.key_gradient,
        );
        vectorize(&products, vectorization);
    }

    /// The plane's units hold the four products' fragments at once: each one's registers, from
    /// the shared plane microkernel's count. Its stages are its routine's to count.
    fn estimate(
        &self,
        item: &AttentionBackwardWorkItem,
        _: &(),
        planes: CubePlanes,
        estimate: &mut KernelEstimate,
    ) {
        let held = HeldProduct::owned_by_keys(
            item,
            item.element,
            self.score,
            self.score_gradient,
            self.value_gradient,
            self.key_gradient,
        );
        estimate.work = HeldProduct::plane_work(&held, planes.width);
    }
}

/// [`PlaneKeyGradientMicrokernel::tiling`]: its stage, walked through all of `Q`, and that walk
/// through every head of the group.
fn tiling(plane: &PlaneKeyGradientMicrokernel) -> Levels {
    plane.step_tiling().walk_every(&[Q]).walk_every(&[G])
}

/// Both gradients' tile: the keys by one head's queries by the head and value dims whole, one
/// step of queries a stage.
fn step_tiling(
    key_gradient: PlaneFragmentMatmulMicrokernel,
    value_gradient: PlaneFragmentMatmulMicrokernel,
) -> Levels {
    Levels::leaf(&[
        (S, key_gradient.tile_extent(S)),
        (G, 1),
        (Q, key_gradient.tile_extent(Q)),
        (D, key_gradient.tile_extent(D)),
        (DV, value_gradient.tile_extent(DV)),
    ])
    .walk(&[(Q, 1)])
}

/// [`PlaneKeyGradientMicrokernel::window_bytes`]: its staged keys and values, and what it walks
/// with.
fn window_bytes(plane: &PlaneKeyGradientMicrokernel, item: &AttentionBackwardWorkItem) -> usize {
    plane.seq_kv() * item.staged_row_bytes() + plane.walk_bytes(item)
}

/// [`PlaneKeyGradientMicrokernel::walk_bytes`]: the windows over a step, and what the two
/// gradients' sums bounce through at once.
fn walk_bytes(plane: &PlaneKeyGradientMicrokernel, item: &AttentionBackwardWorkItem) -> usize {
    let scratch = plane.holding.scratch;
    let bounced = plane
        .key_gradient
        .scratch_bytes(&item.key_gradient(item.element), scratch)
        + plane
            .value_gradient
            .scratch_bytes(&item.value_gradient(item.element), scratch);
    let cells = plane.seq_kv() * plane.seq_q();
    plane.holding.window_bytes(cells, item) + bounced
}

/// [`PlaneKeyGradientMicrokernel::vectorize`]: each gradient's drain, each of its `products`'
/// own, and the key's rows.
fn vectorize(
    products: &[ProductBinder<PlaneFragmentMatmulMicrokernel>; 4],
    vectorization: &mut Vectorization<AttentionBackwardOperand>,
) {
    for product in products {
        product.bind_drain(vectorization);
    }
    for product in products {
        product.bind(vectorization);
    }
    vectorization.restate(AttentionBackwardOperand::key_rows(), Some);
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

    /// The listed whole grid declines on NVIDIA, whose keys' gradient there drains on an
    /// instruction that bounces nothing: its units scale their own cells, so the setting would
    /// race the one-tile one for the same kernel.
    #[test]
    fn the_listed_whole_grid_declines_where_the_sums_bounce_nothing() {
        let settings = PlaneKeyGradientMicrokernelSettings::DEFAULT.whole_grid();
        assert!(PlaneKeyGradientMicrokernelSettings::LISTED.contains(&settings));
        assert_eq!(
            PlaneKeyGradientMicrokernel::candidates(&nvidia(), &item(), &settings).count(),
            0
        );
    }

    /// An item with no head or no value dim declines on its cause.
    #[test]
    fn an_empty_dim_declines() {
        let settings = PlaneKeyGradientMicrokernelSettings::DEFAULT;
        for (head_dim, val_dim) in [(0, 64), (64, 0)] {
            let item = AttentionBackwardWorkItem {
                head_dim,
                val_dim,
                ..item()
            };
            let best = PlaneKeyGradientMicrokernel::best(&nvidia(), &item, &settings);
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
        for settings in PlaneKeyGradientMicrokernel::settings(&hw) {
            assert_eq!(
                PlaneKeyGradientMicrokernel::candidates(&hw, &item(), &settings).count(),
                0,
                "{settings}"
            );
        }
    }

    /// On NVIDIA every setting the plane lists short of a whole grid finds the tile's picks, the
    /// held ones keeping both sums in their registers; on an M2, whose one `8 × 8 × 8` both
    /// transports offer, the plane reads its sums through windows only, its whole grid included.
    #[test]
    fn the_held_planes_run_where_a_sum_stays_in_its_registers() {
        let (nvidia, m2) = (nvidia(), m2());
        let listed = PlaneKeyGradientMicrokernelSettings::LISTED;
        let short_of_whole_grid = |settings: &&PlaneKeyGradientMicrokernelSettings| {
            settings.scratch != Scratch::WholeGrid
        };
        for settings in listed.iter().filter(short_of_whole_grid) {
            let on_nvidia =
                PlaneKeyGradientMicrokernel::candidates(&nvidia, &item(), settings).count();
            assert_ne!(on_nvidia, 0, "{settings} on NVIDIA finds no plane");
        }
        for settings in &listed {
            let held = settings.score == ScoreHolder::Fragments;
            let on_m2 = PlaneKeyGradientMicrokernel::candidates(&m2, &item(), settings).count();
            assert_eq!(on_m2 == 0, held, "{settings} on an M2");
        }
    }
}
