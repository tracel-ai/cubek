use crate::attention::StepRange;
use crate::attention::plane::ScoreHolder;
use crate::attention_backward::base::{HeldProduct, ProductBinder, ScoreHolding};
use crate::attention_backward::key_gradient::cube::CubeKeyGradientMicrokernel;
use crate::attention_backward::key_gradient::hypercube::HypercubeKeyGradientMicrokernelSettings;
use crate::attention_backward::{AttentionBackwardOperand, AttentionBackwardWorkItem};
use crate::matmul::MatmulWorkItem;
use crate::matmul::plane::PlaneFragmentMatmulMicrokernel;
use core::num::NonZeroUsize;
use cubecl::tile::launch::{Decline, VectorRequirement, Vectorization};
use cubecl::tile::stage::Pipelining;
use cubecl::tile::{Levels, Region, Scratch, Tile};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};
use cubek_std::Hardware;
use cubek_std::microkernel::{CubePlanes, KernelEstimate, Microkernel, UnitWork};

/// Every cube of the launch owning a box of keys of one key head, as the cube microkernel does,
/// and adding its share of the query's gradient into one sum every cube that sees those queries
/// adds into: that sum is the hypercube's dependent work.
///
/// Each plane takes every stage with the plane microkernel's step, then contracts
/// `scale · score_gradient · key` for the stage's queries out of the score's gradient the step
/// leaves cast in its window. The planes, which split the stage's keys, meet in shared memory, and
/// the cube adds their sum into the query's gradient atomically, once a stage.
///
/// # Assumptions
///
/// - A function taking a work item reads the one [`candidates`](Microkernel::candidates) built it
///   for.
///
/// # Guarantees
///
/// - [`key_gradient`](Self::key_gradient) writes both of its own gradients whole, never adding
///   into what the tiles held, and only adds into the query's gradient.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HypercubeKeyGradientMicrokernel {
    /// Every cube's microkernel.
    #[cube(comptime)]
    cube: CubeKeyGradientMicrokernel,
    /// The query gradient's fragments: a stage's queries by the whole head dim, walking the
    /// plane's keys.
    #[cube(comptime)]
    query_gradient: PlaneFragmentMatmulMicrokernel,
    /// What each plane's part of the query's gradient bounces through as it is scaled: the
    /// settings' scratch on the share's own instruction, none where it drains without bouncing.
    #[cube(comptime)]
    share_scratch: Scratch,
}

/// How a cube's planes sum a stage's share of the query's gradient.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QueryGradientMeeting {
    /// The planes split the keys and read the score through windows: they meet in shared memory,
    /// and the cube adds their sum once.
    SharedMemory,
    /// Each plane adds its own rows, meeting no other.
    Apart,
}

#[cube]
impl HypercubeKeyGradientMicrokernel {
    /// One cube's keys of one key head, as [`CubeKeyGradientMicrokernel::key_gradient`] walks
    /// them, each stage then sharing its queries' part of the query's gradient. Run by every unit
    /// of one cube together, which reads every input tile.
    ///
    /// # Assumptions
    ///
    /// - The assumptions of [`CubeKeyGradientMicrokernel::key_gradient`].
    /// - `query_gradient` is windowed to `cube`, and adds atomically.
    ///
    /// # Guarantees
    ///
    /// - `key_gradient` and `value_gradient` hold what
    ///   [`CubeKeyGradientMicrokernel::key_gradient`] writes.
    /// - `query_gradient` gains `scale · score_gradient · key` for each stage's queries, added
    ///   atomically, as every cube that sees those queries adds.
    /// - Every unit of the cube reaches each cube barrier: the cube walks one count of steps.
    #[allow(clippy::too_many_arguments)]
    pub fn key_gradient<EA: Float, ES: Float>(
        &self,
        cube: &Region,
        key_gradient: &Tile,
        value_gradient: &Tile,
        query_gradient: &Tile,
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
    ) {
        comptime!(self.cube)
            .runtime()
            .key_gradient_sharing::<EA, ES>(
                cube,
                key_gradient,
                value_gradient,
                query_gradient,
                query,
                key,
                value,
                out_gradient,
                logsumexp,
                delta,
                bias,
                steps,
                scale,
                comptime!(self.query_gradient),
                comptime!(self.share_scratch),
                pipelining,
            )
    }
}

impl HypercubeKeyGradientMicrokernel {
    /// The cube microkernel's levels: a cube's planes along its keys, walked through all of `Q`
    /// and every head of the group.
    pub fn tiling(&self) -> Levels {
        self.cube.tiling()
    }

    /// Keys a cube's box holds.
    pub fn seq_kv(&self) -> usize {
        self.cube.seq_kv()
    }

    /// Queries one stage holds.
    pub fn seq_q(&self) -> usize {
        self.cube.seq_q()
    }

    /// Planes a cube holds.
    pub fn plane_count(&self) -> usize {
        self.cube.plane_count()
    }

    /// Every cube's microkernel, whose walk owned by keys each cube runs.
    pub fn cube(&self) -> CubeKeyGradientMicrokernel {
        self.cube
    }

    /// Bytes of shared memory one cube holds beside its stages, outside its walk: the cube
    /// microkernel's, and, its score held in fragments, the window each step leaves the score's
    /// gradient cast in for the share to read transposed.
    pub fn window_bytes(&self, item: &AttentionBackwardWorkItem) -> usize {
        window_bytes(self, item)
    }

    /// Bytes of shared memory the walk's body opens for a stage's share of the query's gradient:
    /// the fragments every plane's part bounces through, and, where planes split the keys and read
    /// the score through windows, the sum they meet in. A walk holds them once a body it expands
    /// ([`RingLayout::body_count`]).
    ///
    /// [`RingLayout::body_count`]: cubek_std::microkernel::RingLayout::body_count
    pub fn share_bytes(&self, item: &AttentionBackwardWorkItem) -> usize {
        share_bytes(self, item)
    }

    /// How its planes sum a stage's share of the query's gradient: in shared memory where they
    /// split the keys and read the score through windows; apart where the cube holds one plane,
    /// or its planes hold their score and add their own rows.
    pub fn meeting(&self) -> QueryGradientMeeting {
        meeting(self)
    }
}

impl HypercubeKeyGradientMicrokernel {
    /// The hypercube over `cube`, its share of the query's gradient, `query_item`, on the score's
    /// instruction over the plane's own box: its rows a stage's queries, its contraction the
    /// plane's keys, each in the instruction's own steps, which a manual `mma`'s `m` and `n` make
    /// differ. A cube reading its score through windows has each plane take every query of a
    /// stage over its own keys; one holding it has each take its own rows of them over all the
    /// cube's keys, which the planes split evenly ([`held_split`]). Its
    /// parts bounce through the settings' `scratch` where the share's instruction bounces any
    /// ([`ScoreHolding::new`]).
    ///
    /// `None` where the head dim, `head`, is no whole count of the instruction's `n`, a held
    /// cube's planes split no stage evenly, a plane's part is one fragment, the keys it
    /// contracts are no whole count of the instruction's `k`, or `scratch` asks a whole grid that
    /// neither the cube's sums nor the share bounce ([`ScoreHolding::keeping`]).
    fn sharing(
        hw: &Hardware,
        query_item: &MatmulWorkItem,
        head: usize,
        cube: CubeKeyGradientMicrokernel,
        scratch: Scratch,
    ) -> Option<Self> {
        let plane = cube.plane();
        let [(_, m), (_, n), (_, k)] = plane.score().instruction().shape();
        let head_columns = steps(head, n)?;
        let (rows, columns, keys) = match plane.holder() {
            ScoreHolder::Window => (plane.seq_q(), head_columns.get(), plane.seq_kv()),
            ScoreHolder::Fragments => {
                held_split(cube.plane_count(), plane.seq_q(), m, head_columns)
                    .map(|(rows, columns)| (rows, columns, cube.seq_kv()))?
            }
        };
        let query_rows = steps(rows, m)?;
        let part_columns = NonZeroUsize::new(columns)?;
        // A part of one fragment contracts at no grid level: the held contraction steps a grid of
        // fragments.
        if query_rows.get() * part_columns.get() == 1 {
            return None;
        }
        let key_steps = steps(keys, k)?;
        let query_gradient =
            plane
                .score()
                .beside(hw, query_item, query_rows, part_columns, key_steps);
        let share = ScoreHolding::new(plane.holder(), scratch, &query_gradient);
        // A whole grid that neither the sums nor the share bounce runs as one tile does.
        plane
            .holding()
            .keeping(scratch)
            .or(share.keeping(scratch))?;
        Some(Self {
            cube,
            share_scratch: share.scratch,
            query_gradient,
        })
    }
}

/// Its cube's microkernel.
impl core::fmt::Display for HypercubeKeyGradientMicrokernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}", self.cube)
    }
}

impl Microkernel for HypercubeKeyGradientMicrokernel {
    type WorkItem = AttentionBackwardWorkItem;
    type Settings = HypercubeKeyGradientMicrokernelSettings;
    type Operand = AttentionBackwardOperand;
    type CubeSpace = ();

    const DECLINE: &'static str = "the hypercube backward microkernel runs the cube microkernel \
         on a cmma instruction, or a manual mma of 16-bit operands whose accumulator the device \
         reads as its A, of the operands' element summing in f32, whose k divides the head and \
         value dims and a stage's queries and whose n divides the head and value dims, on a \
         device that commits to one plane width; its share of the query's gradient on \
         the score's instruction, whose n divides the head dim and whose k divides the keys a \
         plane contracts, each plane's part a whole count of its m along a stage's rows and more \
         than one fragment, a held cube's planes splitting each stage's rows in whole fragments \
         and the head dim evenly; and a whole grid of scratch asked only where the sums' or the \
         share's instruction drains through shared memory";

    fn refusal(
        hw: &Hardware,
        item: &AttentionBackwardWorkItem,
        settings: &Self::Settings,
    ) -> Decline {
        let offered = hw.offers_instruction_for(item.element, item.element, item.sum);
        Self::matrix_refusal(hw, settings, offered)
    }

    /// The list its Settings keep.
    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        Self::Settings::listed()
    }

    /// An item with a head and a value dim.
    fn admits(item: &AttentionBackwardWorkItem) -> Result<(), Decline> {
        CubeKeyGradientMicrokernel::admits(item)
    }

    /// The cube microkernel's pick, its sums' scratch kept where it changes nothing on them,
    /// sharing the query's gradient on its score's
    /// instruction: a stage's queries by the head dim, walking the plane's keys in steps of its
    /// `k`. None where a whole grid asked bounces neither the sums nor the share.
    fn candidates(
        hw: &Hardware,
        item: &AttentionBackwardWorkItem,
        settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        let query_item = item.summed_query_gradient(item.element);
        let (head, scratch) = (item.head_dim, settings.cube.plane.scratch);
        CubeKeyGradientMicrokernel::picked(hw, item, settings.cube)
            .and_then(|cube| Self::sharing(hw, &query_item, head, cube, scratch))
            .into_iter()
    }

    /// Its cube's, and the query's gradient's on the operands the share binds.
    fn vectorize(&self, _: &(), vectorization: &mut Vectorization<AttentionBackwardOperand>) {
        self.cube.vectorize(&(), vectorization);
        vectorize_share(self.query_gradient, vectorization);
    }

    /// Its cube's work, and the query's gradient's beside it on the same instruction.
    fn estimate(
        &self,
        item: &AttentionBackwardWorkItem,
        _: &(),
        planes: CubePlanes,
        estimate: &mut KernelEstimate,
    ) {
        self.cube.estimate(item, &(), planes, estimate);
        estimate.work = beside_share(self, item, estimate.work, planes.width);
    }
}

/// `extent` in steps of `step`, where they divide it: the share's fragments of the part its
/// planes split ([`PlaneFragmentMatmulMicrokernel::beside`]).
fn steps(extent: usize, step: usize) -> Option<NonZeroUsize> {
    NonZeroUsize::new(extent / step).filter(|_| extent.is_multiple_of(step))
}

/// How a held cube's `planes` planes split a stage's part of `rows` rows by `columns` fragments
/// of the head dim, in a grid: as many ways along the rows as whole fragments of `m` rows allow,
/// the rest along the columns. Each plane's part, its rows and its columns; `None` where the rest
/// does not divide the columns.
fn held_split(
    planes: usize,
    rows: usize,
    m: usize,
    columns: NonZeroUsize,
) -> Option<(usize, usize)> {
    let along_rows = (1..=planes)
        .rev()
        .find(|&ways| planes.is_multiple_of(ways) && rows.is_multiple_of(ways * m))?;
    let along_columns = planes / along_rows;
    let columns = columns.get();
    columns
        .is_multiple_of(along_columns)
        .then(|| (rows / along_rows, columns / along_columns))
}

/// [`HypercubeKeyGradientMicrokernel::window_bytes`].
fn window_bytes(
    hypercube: &HypercubeKeyGradientMicrokernel,
    item: &AttentionBackwardWorkItem,
) -> usize {
    let left = match hypercube.cube.holder() {
        ScoreHolder::Fragments => hypercube.seq_kv() * hypercube.seq_q() * item.element.size(),
        ScoreHolder::Window => 0,
    };
    hypercube.cube.window_bytes(item) + left
}

/// [`HypercubeKeyGradientMicrokernel::share_bytes`].
fn share_bytes(
    hypercube: &HypercubeKeyGradientMicrokernel,
    item: &AttentionBackwardWorkItem,
) -> usize {
    let bounced = hypercube.query_gradient.scratch_bytes(
        &item.summed_query_gradient(item.element),
        hypercube.share_scratch,
    );
    let met = match hypercube.meeting() {
        QueryGradientMeeting::SharedMemory => hypercube.seq_q() * item.head_dim * item.sum.size(),
        QueryGradientMeeting::Apart => 0,
    };
    hypercube.plane_count() * bounced + met
}

/// [`HypercubeKeyGradientMicrokernel::meeting`].
fn meeting(hypercube: &HypercubeKeyGradientMicrokernel) -> QueryGradientMeeting {
    match (hypercube.plane_count(), hypercube.cube.holder()) {
        (1, _) | (_, ScoreHolder::Fragments) => QueryGradientMeeting::Apart,
        (_, ScoreHolder::Window) => QueryGradientMeeting::SharedMemory,
    }
}

/// [`HypercubeKeyGradientMicrokernel::vectorize`] past its cube's: the query gradient's product
/// reads the keys, and adds into the sum a value at a time, as an atomic element is added.
fn vectorize_share(
    query_gradient: PlaneFragmentMatmulMicrokernel,
    vectorization: &mut Vectorization<AttentionBackwardOperand>,
) {
    use AttentionBackwardOperand as Operand;
    let share = ProductBinder::new(
        query_gradient,
        None,
        Some(Operand::Key),
        Some(Operand::QueryGradient),
    );
    share.bind(vectorization);
    // A unit of a manual-mma fragment holds its cells in pairs along a row: the sum takes a pair
    // at a time, one atomic add of both where the device adds vectors.
    vectorization.require(VectorRequirement::Access {
        operand: Operand::QueryGradient,
        elements: 2,
    });
}

/// [`HypercubeKeyGradientMicrokernel::estimate`] past its cube's `work`: the query gradient's
/// beside it, on a plane `plane_width` units wide.
fn beside_share(
    hypercube: &HypercubeKeyGradientMicrokernel,
    item: &AttentionBackwardWorkItem,
    work: Option<UnitWork>,
    plane_width: usize,
) -> Option<UnitWork> {
    let share = HeldProduct {
        microkernel: hypercube.query_gradient,
        item: item.summed_query_gradient(item.element),
    };
    work.zip(HeldProduct::plane_work(&[share], plane_width))
        .map(|(cube, share)| cube.beside(share))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attention_backward::ATTENTION_BACKWARD_NO_DIMS;
    use crate::attention_backward::key_gradient::cube::CubeKeyGradientMicrokernelSettings;
    use crate::attention_backward::key_gradient::plane::PlaneKeyGradientMicrokernelSettings;
    use cubecl::features::MmaConfig;
    use cubecl::ir::{ElemType, FloatKind};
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

    /// An M2 offering `simdgroup_matrix`'s `8 × 8 × 8` through both transports.
    fn m2() -> Hardware {
        let eight = shape((8, 8, 8));
        devices::offering_mma(
            devices::offering_cmma(
                devices::without_matrix_instructions(devices::m2_pro()),
                [eight],
            ),
            [eight],
        )
    }

    fn item(head_dim: usize) -> AttentionBackwardWorkItem {
        AttentionBackwardWorkItem {
            element: F16,
            sum: F32,
            group: 1,
            head_dim,
            val_dim: head_dim,
        }
    }

    /// The hypercube over cubes of `cube`'s settings.
    fn on(cube: CubeKeyGradientMicrokernelSettings) -> HypercubeKeyGradientMicrokernelSettings {
        HypercubeKeyGradientMicrokernelSettings { cube }
    }

    /// The hypercube over `planes` planes along a cube's keys, each at `plane`.
    fn planes(
        plane: PlaneKeyGradientMicrokernelSettings,
        planes: usize,
    ) -> HypercubeKeyGradientMicrokernelSettings {
        on(CubeKeyGradientMicrokernelSettings {
            plane,
            planes_along_keys: NonZeroUsize::new(planes).unwrap(),
        })
    }

    /// On NVIDIA, planes reading their score through windows over a head dim of 16 share the
    /// query's gradient on the score's cmma, which bounces its cells, while their keys' gradient
    /// drains on a manual `mma`, which bounces none: the share's bytes count every plane's one
    /// tile of scratch.
    #[test]
    fn the_share_counts_the_scratch_its_own_instruction_bounces() {
        let item = item(16);
        let settings = HypercubeKeyGradientMicrokernelSettings::DEFAULT;
        let hypercube = HypercubeKeyGradientMicrokernel::best(&nvidia(), &item, &settings)
            .expect("NVIDIA runs the default hypercube over a head dim of 16");
        assert_eq!(hypercube.cube.holder(), ScoreHolder::Window);
        assert_ne!(hypercube.seq_q(), 16);
        // One tile asked of sums that bounce nothing resolves to none.
        assert_eq!(hypercube.cube.plane().holding().scratch, Scratch::None);
        let product = item.summed_query_gradient(item.element);
        let bounced = hypercube
            .query_gradient
            .scratch_bytes(&product, Scratch::OneTile);
        assert_ne!(bounced, 0);
        let met = hypercube.seq_q() * item.head_dim * item.sum.size();
        assert_eq!(
            hypercube.share_bytes(&item),
            hypercube.plane_count() * bounced + met
        );
    }

    /// On the same device and head dim, the listed whole grid declines in the cube, whose sums
    /// bounce nothing, but runs in the hypercube, whose share bounces it: the share's bytes count
    /// every plane's whole grid.
    #[test]
    fn the_listed_whole_grid_runs_where_the_share_bounces_it() {
        let (hw, item) = (nvidia(), item(16));
        let settings = on(CubeKeyGradientMicrokernelSettings {
            plane: PlaneKeyGradientMicrokernelSettings::DEFAULT.whole_grid(),
            ..CubeKeyGradientMicrokernelSettings::DEFAULT
        });
        assert!(HypercubeKeyGradientMicrokernelSettings::listed().contains(&settings));
        let cubes = CubeKeyGradientMicrokernel::candidates(&hw, &item, &settings.cube).count();
        assert_eq!(cubes, 0);
        let hypercube = HypercubeKeyGradientMicrokernel::best(&hw, &item, &settings)
            .expect("NVIDIA runs the listed whole grid's hypercube over a head dim of 16");
        assert_eq!(hypercube.cube.plane().holding().scratch, Scratch::None);
        assert_eq!(hypercube.share_scratch, Scratch::WholeGrid);
        let product = item.summed_query_gradient(item.element);
        let bounced = hypercube
            .query_gradient
            .scratch_bytes(&product, Scratch::WholeGrid);
        let one_tile = hypercube
            .query_gradient
            .scratch_bytes(&product, Scratch::OneTile);
        assert!(bounced > one_tile);
        let met = hypercube.seq_q() * item.head_dim * item.sum.size();
        assert_eq!(
            hypercube.share_bytes(&item),
            hypercube.plane_count() * bounced + met
        );
    }

    /// On NVIDIA, held planes and their share run on the manual `mma`, which bounces nothing: a
    /// whole grid there runs as one tile does, and declines while one tile runs.
    #[test]
    fn a_whole_grid_nothing_bounces_declines() {
        let (hw, item) = (nvidia(), item(64));
        let held = PlaneKeyGradientMicrokernelSettings::DEFAULT.score_in_fragments();
        let one_tile = planes(held, 2);
        let hypercubes = HypercubeKeyGradientMicrokernel::candidates(&hw, &item, &one_tile).count();
        assert_ne!(hypercubes, 0);
        let whole_grid = planes(held.whole_grid(), 2);
        let hypercubes =
            HypercubeKeyGradientMicrokernel::candidates(&hw, &item, &whole_grid).count();
        assert_eq!(hypercubes, 0);
    }

    /// Planes splitting a cube's keys and reading their score through windows meet in shared
    /// memory.
    #[test]
    fn planes_reading_windows_meet_in_shared_memory() {
        let settings = HypercubeKeyGradientMicrokernelSettings::DEFAULT;
        let hypercube = HypercubeKeyGradientMicrokernel::best(&nvidia(), &item(16), &settings)
            .expect("NVIDIA runs the default hypercube over a head dim of 16");
        assert_eq!(hypercube.meeting(), QueryGradientMeeting::SharedMemory);
    }

    /// A cube of one plane meets no other.
    #[test]
    fn one_plane_adds_apart() {
        let settings = planes(PlaneKeyGradientMicrokernelSettings::DEFAULT, 1);
        let hypercube = HypercubeKeyGradientMicrokernel::best(&nvidia(), &item(16), &settings)
            .expect("NVIDIA runs a hypercube of one plane a cube over a head dim of 16");
        assert_eq!(hypercube.meeting(), QueryGradientMeeting::Apart);
    }

    /// Planes holding their score add their own rows apart.
    #[test]
    fn planes_holding_their_score_add_apart() {
        let plane = PlaneKeyGradientMicrokernelSettings::DEFAULT.score_in_fragments();
        let hypercube =
            HypercubeKeyGradientMicrokernel::best(&nvidia(), &item(64), &planes(plane, 2))
                .expect("NVIDIA runs a held hypercube");
        assert_eq!(hypercube.meeting(), QueryGradientMeeting::Apart);
    }

    /// On an M2, a plane of one fragment each way over a head dim of one fragment shares a part of
    /// one fragment, which contracts at no grid level: the cube runs, the hypercube declines.
    #[test]
    fn a_part_of_one_fragment_declines() {
        let (hw, item) = (m2(), item(8));
        let settings = planes(PlaneKeyGradientMicrokernelSettings::fragments(1, 1), 2);
        let cubes = CubeKeyGradientMicrokernel::candidates(&hw, &item, &settings.cube).count();
        assert_ne!(cubes, 0);
        let hypercubes = HypercubeKeyGradientMicrokernel::candidates(&hw, &item, &settings).count();
        assert_eq!(hypercubes, 0);
    }

    /// On NVIDIA, eight held planes over a stage of one fragment of queries split it along the
    /// head dim only, whose four fragments of 32 they cannot share evenly: the cube runs, the
    /// hypercube declines.
    #[test]
    fn held_planes_that_split_no_stage_evenly_decline() {
        let plane = PlaneKeyGradientMicrokernelSettings::fragments(1, 1).score_in_fragments();
        let (hw, item, settings) = (nvidia(), item(32), planes(plane, 8));
        let cubes = CubeKeyGradientMicrokernel::candidates(&hw, &item, &settings.cube).count();
        assert_ne!(cubes, 0);
        let hypercubes = HypercubeKeyGradientMicrokernel::candidates(&hw, &item, &settings).count();
        assert_eq!(hypercubes, 0);
    }

    /// On NVIDIA over a head dim of 64, the score of a plane reading it through windows takes a
    /// manual `mma` stated the whole head dim deep, more than the plane's keys: the share would
    /// contract no whole count of its `k`, so the cube runs and the hypercube declines.
    #[test]
    fn keys_short_of_the_instruction_k_decline() {
        let (hw, item) = (nvidia(), item(64));
        let settings = HypercubeKeyGradientMicrokernelSettings::DEFAULT;
        let cubes = CubeKeyGradientMicrokernel::candidates(&hw, &item, &settings.cube).count();
        assert_ne!(cubes, 0);
        let hypercubes = HypercubeKeyGradientMicrokernel::candidates(&hw, &item, &settings).count();
        assert_eq!(hypercubes, 0);
    }

    /// An item with no head or no value dim declines on its cause.
    #[test]
    fn an_empty_dim_declines() {
        let settings = HypercubeKeyGradientMicrokernelSettings::DEFAULT;
        for (head_dim, val_dim) in [(0, 64), (64, 0)] {
            let item = AttentionBackwardWorkItem {
                head_dim,
                val_dim,
                ..item(64)
            };
            let best = HypercubeKeyGradientMicrokernel::best(&nvidia(), &item, &settings);
            assert_eq!(
                best,
                Err(ATTENTION_BACKWARD_NO_DIMS),
                "{head_dim}x{val_dim}"
            );
        }
    }
}
