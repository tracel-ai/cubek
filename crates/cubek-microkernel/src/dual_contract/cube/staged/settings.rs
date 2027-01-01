use crate::dual_contract::CacheLines;
use crate::dual_contract::cube::CubePlaneLayout;
use crate::dual_contract::plane::{
    LhsHolder, PlaneFragmentDualContractMicrokernel, PlaneFragmentDualContractMicrokernelSettings,
    ScoreHolder,
};
use core::num::NonZeroUsize;
use cubecl::tile::Scratch;
use cubecl::tile::stage::Pipelining;
use cubek_std::microkernel::{FRAGMENTS_AHEAD, Microkernel, StageLayout};
use cubek_std::{Hardware, manual_mma};

/// The settings of the plane fragments on each of its planes, the heads a cube holds and the planes
/// each head's queries and keys are laid over, and how the cube holds its stages of keys and
/// values: how many at once, where the next one waits, and how each is laid out.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedDualContractMicrokernelSettings {
    pub plane: PlaneFragmentDualContractMicrokernelSettings,
    /// Heads of the group one cube holds, which read the keys it stages.
    pub heads: NonZeroUsize,
    /// Planes along one head's queries.
    pub planes_along_queries: NonZeroUsize,
    /// Planes along the keys of the same rows, each taking its block of every stage.
    pub planes_along_keys: NonZeroUsize,
    /// Planes splitting the value dim of the same rows, each accumulating its slice of the output.
    pub planes_along_values: NonZeroUsize,
    /// Stages of keys and values in flight while its planes take one, that one included, and how
    /// its planes' products load their fragments out of them. Where each stage waits and the
    /// engine that fills it are the tile's.
    pub pipelining: Pipelining,
    /// How each of them is laid out in shared memory.
    pub layout: StageLayout,
}

impl CubeStagedDualContractMicrokernelSettings {
    /// The lead over plane fragments: a fragment of rows and one of keys a plane, four heads a
    /// cube, what a cube holds for a head dim of 128 in `f32` within 32 KiB of shared memory, its
    /// stages in padded rows: a row a chunk longer puts the rows a fragment reads together in
    /// other banks.
    pub const DEFAULT: Self = Self {
        plane: PlaneFragmentDualContractMicrokernelSettings::fragments(1, 1),
        heads: NonZeroUsize::new(4).unwrap(),
        planes_along_queries: NonZeroUsize::new(1).unwrap(),
        planes_along_keys: NonZeroUsize::new(1).unwrap(),
        planes_along_values: NonZeroUsize::new(1).unwrap(),
        pipelining: Pipelining::SINGLE,
        layout: StageLayout::PaddedRows,
    };

    /// The cube's settings worth trying on `hw`, this lead first. Only those whose planes lay their
    /// stages and hold their query as named (`laid_as_named`, `held_as_named`).
    pub fn listed(self, hw: &Hardware) -> Vec<Self> {
        Self::fragments_listed(self, self.plane)
            .into_iter()
            .filter(|settings| {
                settings.laid_as_named(hw)
                    && settings.held_as_named(hw)
                    && settings.splits_values_as_named(hw)
            })
            .collect()
    }

    /// Whether these settings target single-query decode with a register-held query and fragment
    /// scores over swizzled `(1, 4)` or `(1, 8)` stages (`planes_along_queries == 1`,
    /// `planes_along_keys ∈ {1, 2, 4}`).
    ///
    /// # Guarantees
    ///
    /// - Returns `true` if and only if `self.plane.query == LhsHolder::Registers`,
    ///   `self.plane.score == ScoreHolder::Fragments`, `self.plane.seq_q == 1`,
    ///   `self.plane.seq_kv ∈ {4, 8}`, `self.plane.value_lines == CacheLines::AsStored`,
    ///   `self.planes_along_queries == 1`, `self.planes_along_keys ∈ {1, 2, 4}`, and
    ///   `self.layout == StageLayout::SwizzledBlocks`.
    pub fn is_decode_held_query(&self) -> bool {
        self.plane.query == LhsHolder::Registers
            && self.plane.score == ScoreHolder::Fragments
            && self.plane.seq_q.get() == 1
            && matches!(self.plane.seq_kv.get(), 4 | 8)
            && self.plane.value_lines == CacheLines::AsStored
            && self.planes_along_queries.get() == 1
            && matches!(self.planes_along_keys.get(), 1 | 2 | 4)
            && self.layout == StageLayout::SwizzledBlocks
    }
}

impl CubeStagedDualContractMicrokernelSettings {
    /// The planes it asks a cube for, before an item's group bounds its heads.
    pub(crate) fn plane_layout(&self) -> CubePlaneLayout {
        CubePlaneLayout::new(
            self.heads,
            self.planes_along_queries,
            self.planes_along_keys,
        )
        .with_planes_along_values(self.planes_along_values)
    }

    /// Why a cube declines planes that split the keys beside more than one plane along a head's
    /// queries: the softmax state they merge lies in slots indexed by their place along the keys.
    pub(crate) const ROW_GROUPS_SHARE_SLOTS: &str = "planes that split the keys merge their \
         softmax state in slots indexed by their place along the keys alone, so they hold one \
         head and one plane along its queries";

    /// Why a cube may decline planes that split the keys of several heads: the item's group
    /// bounds its heads, which the settings alone do not tell.
    pub(crate) const SPLIT_KEYS_ON_ONE_HEAD: &str = "planes that split the keys hold one head of \
         the item's group, and run on plane fragments the device runs";

    /// Maximum key-splitting planes unrolled by the intra-cube fragment-score merge.
    pub(crate) const MAX_FRAGMENT_SPLIT_KEYS_COUNT: usize = 8;

    /// Maximum query rows per plane unrolled by the intra-cube fragment-score merge.
    pub(crate) const MAX_FRAGMENT_MERGE_QUERY_COUNT: usize = 64;

    /// Why a cube declines splitting the value dim across windowed-score planes: their score
    /// window is indexed by `[G, Q, S]`, so all values of a row stay in one plane.
    pub(crate) const WINDOW_SPLITS_VALUES: &str = "windowed-score planes hold the entire value \
         dim in one plane (planes_along_values == 1)";

    /// Why a cube declines intra-cube fragment-score key splitting past the unroll bound.
    pub(crate) const FRAGMENT_SPLIT_KEYS_PAST_BOUND: &str = "intra-cube fragment-score key \
         splitting supports at most 8 planes along keys and 64 queries per plane";

    /// Why a cube at these settings may find no candidate: windowed-score planes that split the
    /// value dim or split the keys across multiple row groups, fragment-score planes past the
    /// intra-cube merge unroll bound, else the plane fragments' reason.
    pub(crate) fn decline(&self) -> &'static str {
        let merges = self.planes_along_keys.get() > 1;
        let splits_values = self.planes_along_values.get() > 1;
        let along_queries = self.planes_along_queries.get() > 1;
        let past_fragment_split_bound =
            self.planes_along_keys.get() > Self::MAX_FRAGMENT_SPLIT_KEYS_COUNT;
        match (
            self.plane.score,
            splits_values,
            merges,
            past_fragment_split_bound,
            along_queries,
            self.heads.get() > 1,
        ) {
            (ScoreHolder::Window, true, _, _, _, _) => Self::WINDOW_SPLITS_VALUES,
            (ScoreHolder::Window, false, true, _, true, _) => Self::ROW_GROUPS_SHARE_SLOTS,
            (ScoreHolder::Window, false, true, _, false, true) => Self::SPLIT_KEYS_ON_ONE_HEAD,
            (ScoreHolder::Fragments, _, true, true, _, _) => Self::FRAGMENT_SPLIT_KEYS_PAST_BOUND,
            _ => PlaneFragmentDualContractMicrokernel::DECLINE,
        }
    }

    /// Whether a plane on `hw` lays a stage as these settings name it. A swizzled stage is read
    /// swizzled only through the manual `mma`, which hands every row its own address; a cmma
    /// fragment reads a tile off a pointer and a stride, so the tile pads its rows instead
    /// ([`StageStorage::read_by`](cubecl::tile::StageStorage::read_by)), the stage another setting
    /// names. A device without the manual `mma` lists no swizzled stage, so a race times no
    /// kernel twice.
    pub(crate) fn laid_as_named(&self, hw: &Hardware) -> bool {
        self.layout != StageLayout::SwizzledBlocks || manual_mma(hw).next().is_some()
    }

    /// Whether a plane on `hw` holds its query where these settings name it: in registers it is the
    /// `A` of the manual `mma`, which a device that offers none declines.
    pub(crate) fn held_as_named(&self, hw: &Hardware) -> bool {
        self.plane.query == LhsHolder::Stage || manual_mma(hw).next().is_some()
    }

    /// Whether a plane on `hw` can split `val_dim` across planes: splitting requires keeping the
    /// score in manual-MMA fragments (`ScoreHolder::Fragments`) so each `DV` plane owns independent
    /// score registers without colliding in a shared `[G, Q, S]` score window.
    pub(crate) fn splits_values_as_named(&self, hw: &Hardware) -> bool {
        self.planes_along_values.get() == 1 || manual_mma(hw).next().is_some()
    }

    /// Append `item` to `listed` unless `listed` already contains an equal entry.
    pub(crate) fn push_unique<T: PartialEq>(mut listed: Vec<T>, item: T) -> Vec<T> {
        if !listed.contains(&item) {
            listed.push(item);
        }
        listed
    }

    /// A star off `lead`: each larger box of fragments, each count of heads, two and four planes
    /// along a head's queries, two and three stages in flight, each other layout of a stage, the whole grid
    /// bounced at once, and one head a cube with eight and sixteen fragments along its keys, or
    /// with two, four and eight planes along them, so a step reaches the hundreds of keys, with the
    /// default's others; then the larger boxes again in swizzled tiles, which a plane keeping its
    /// score in fragments reads without bank conflicts (`laid_as_named`), the one-by-eight box
    /// among them also on two planes along a head's queries, and the one-by-two box on two heads
    /// and two planes along their queries; then the lead's box with its score the whole head
    /// dim deep; then the one-by-four box two stages in flight, over two and four heads; then
    /// eight planes a cube, four heads by two planes along their queries, on the boxes
    /// and layouts a long causal prompt runs fastest on; then the one-by-two box of the
    /// four-plane split two and three stages in flight; then the lead's box on four planes in
    /// padded rows, two heads by two planes along their queries and one head by four, which a
    /// device of 64 KiB of shared memory holds at a head dim of 256; then eight heads by four planes
    /// holding their query in registers; then the lead two and three stages in flight and in each
    /// other layout, its fragments loaded none and one step ahead; then planes holding fewer
    /// registers: one head by two and by eight planes, the four small planes reading their score
    /// through windows, and the lead and the four small planes with the values along the keys.
    /// Each setting is listed once. The wide steps hold one head because a
    /// step's stages and the heads' windows share one budget; one that still does not fit the
    /// device's shared memory declines there.
    fn fragments_listed(
        lead: Self,
        plane: PlaneFragmentDualContractMicrokernelSettings,
    ) -> Vec<Self> {
        let count = |count: usize| NonZeroUsize::new(count).unwrap();
        let with = move |plane| Self { plane, ..lead };
        let fragments = move |rows: usize, keys: usize| {
            with(PlaneFragmentDualContractMicrokernelSettings {
                seq_q: count(rows),
                seq_kv: count(keys),
                ..plane
            })
        };
        let heads = [1, 2, 8].map(|heads| Self {
            heads: count(heads),
            ..lead
        });
        let split = [2, 4].map(|planes| Self {
            planes_along_queries: count(planes),
            ..lead
        });
        // One head a cube, so the sum of the planes' products fits beside the stages, and the
        // score read through the windows, so the planes' states merge row by row.
        let along_keys = [2, 4, 8].map(|planes| Self {
            plane: PlaneFragmentDualContractMicrokernelSettings {
                score: ScoreHolder::Window,
                ..plane
            },
            heads: count(1),
            planes_along_keys: count(planes),
            ..lead
        });
        let pipelined_lead =
            [Pipelining::DOUBLE, Pipelining::TRIPLE].map(|pipelining| Self { pipelining, ..lead });
        let layouts = [
            StageLayout::Strided,
            StageLayout::Blocks,
            StageLayout::PaddedBlocks,
            StageLayout::SwizzledBlocks,
        ]
        .map(|layout| Self { layout, ..lead });
        let whole = Self {
            plane: PlaneFragmentDualContractMicrokernelSettings {
                scratch: Scratch::WholeGrid,
                ..plane
            },
            ..lead
        };
        let wide = [8, 16].map(|keys| Self {
            plane: PlaneFragmentDualContractMicrokernelSettings {
                seq_kv: count(keys),
                ..plane
            },
            heads: count(1),
            ..lead
        });
        let swizzled = [(2, 4), (2, 8), (1, 8)].map(|(rows, keys)| Self {
            layout: StageLayout::SwizzledBlocks,
            ..fragments(rows, keys)
        });
        // A prompt of few heads leaves the device short of cubes, one a box of queries for every
        // four heads: more planes on each box are what it has left to run. On Qwen3-0.6B's prompt
        // of 512 on an RTX PRO 6000, two planes along the queries take the one-by-eight box from
        // 74 to 49 µs; on Qwen3-8B, whose cubes already fill the device, they cost 4%. Four were
        // slower than two on both.
        let swizzled_split = Self {
            planes_along_queries: count(2),
            ..swizzled[2]
        };
        // Four planes a cube sharing each stage, two heads over two boxes of queries, each plane a
        // one-by-two box: thirty-two rows over sixteen keys a step, the work a step of the attention
        // Apple ships for Metal does. On an M2 Pro (Qwen3-0.6B's 16/8 heads, and Qwen3-4B's 32/8)
        // it was the fastest cube setting, 5 to 16% under the lead taking its queries last first, at
        // 512 and 2048 queries, while MSL picked a vector's lane at a run-time index through a
        // chain of selects; since each lane loads alone (cubecl's scalar extract pass), the lead
        // is 8 to 25% under it there.
        let four_planes_split = Self {
            heads: count(2),
            planes_along_queries: count(2),
            layout: StageLayout::SwizzledBlocks,
            ..fragments(1, 2)
        };
        // Eight planes a cube, four heads by two planes along their queries: the shapes that run a
        // long causal prompt fastest. On an RTX PRO 6000, a 6016 by 8192 causal `f16` prompt
        // (32/8 heads, head dim 128) with the boxes last first, against 1560 µs for FlashInfer:
        // the one-by-eight box on two slots the copy engine fills, the query copied by it too,
        // 1455 µs; the one-by-four on two such slots in padded tiles, 1558 µs;
        // the one-by-eight on one slot with the next stage waiting in registers, 1618 µs in padded
        // tiles and 1700 µs swizzled; the two-by-four on two slots the copy engine fills, 1650 µs.
        // The fastest one-by-two box, on three slots, takes 1798 µs there. Two stages in flight
        // each: whether the next waits in a slot the copy engine fills or in registers is the
        // tile's, so the one-by-eight box swizzled is listed once.
        let eight_warps = [
            (1, 8, StageLayout::SwizzledBlocks),
            (1, 8, StageLayout::PaddedBlocks),
            (1, 4, StageLayout::PaddedBlocks),
            (2, 4, StageLayout::SwizzledBlocks),
        ]
        .map(|(rows, keys, layout)| Self {
            heads: count(4),
            planes_along_queries: count(2),
            pipelining: Pipelining::DOUBLE,
            layout,
            ..fragments(rows, keys)
        });
        // The copy engine lands a stage while the planes contract the one before, so it wants a
        // second slot. On Qwen3-8B's last 8k prompt chunk on an RTX PRO 6000 (32/8 heads, 512
        // queries over 8192 keys), the one-by-four box on two such slots takes 301 µs on two heads
        // and four planes along their queries, 305 µs on four heads and two.
        let copied = [
            (2, 4, StageLayout::SwizzledBlocks),
            (4, 2, StageLayout::PaddedBlocks),
        ]
        .map(|(heads, planes, layout)| Self {
            heads: count(heads),
            planes_along_queries: count(planes),
            pipelining: Pipelining::DOUBLE,
            layout,
            ..fragments(1, 4)
        });
        // The one-by-two box of the four-plane split, its stages landed by the copy engine while
        // the planes contract the one before: sixteen keys a step, small enough that three slots
        // fit with room to spare. On an RTX PRO 6000 (Qwen3-8B's 32/8 heads, head dim 128, 512
        // queries last first), against the same box on one slot its units copy: 45.1 to 34.8 µs
        // over 512 keys, 137.2 to 94.2 over 2048, 499.7 to 325.7 over 8192 and 1968 to 1255 over
        // 32768, three slots ahead of two from 2048 keys up; four heads a cube were 5% behind two,
        // and four planes along the queries 4% behind two. The one-by-eight box on two such slots
        // is 1.15 to 1.22 times as fast again: 96.3 to 84.0 µs over 2048 keys, 342.0 to 284.7 over
        // 8192 and 1324 to 1085 over 32768, timed in one run. The four-head double-buffered
        // `PaddedBlocks` entry serves element-wise strided-read targets where `PaddedBlocks`
        // transposes values along `S` in shared memory (unlike `SwizzledBlocks`, which does not).
        let pipelined = [
            (2, Pipelining::TRIPLE, StageLayout::SwizzledBlocks),
            (2, Pipelining::DOUBLE, StageLayout::SwizzledBlocks),
            (4, Pipelining::TRIPLE, StageLayout::SwizzledBlocks),
            (4, Pipelining::DOUBLE, StageLayout::PaddedBlocks),
        ]
        .map(|(heads, pipelining, layout)| Self {
            heads: count(heads),
            pipelining,
            layout,
            ..four_planes_split
        });
        // Four planes a cube, each a one-by-one box over stages in padded rows, as two heads by two
        // planes along their queries or one head by four: what a device of 64 KiB of shared memory
        // holds at a head dim of 256, where a larger box's stages do not fit and a plane holds its
        // output sixteen fragments wide. On an R9700 (512 queries over 4096 keys, last first),
        // two heads by two planes takes 1.11 ms over six query heads to a key head at a head dim of
        // 256 against 1.66 ms for the fastest plane shuffle, 3.21 against 6.73 over 24 to 4, and at
        // a head dim of 128, 2.34 against 7.01 ms over 48 to 8. One head by four planes was within
        // 3% of it on each.
        let four_small_planes = [(2, 2), (1, 4)].map(|(heads, planes)| Self {
            heads: count(heads),
            planes_along_queries: count(planes),
            layout: StageLayout::PaddedRows,
            ..lead
        });
        // A cube sharing each stage with every head of the group, four planes along each head's
        // queries. Every plane holds its query in registers, so the cube's shared memory holds keys
        // and values alone, the values along the keys for a fragment to load whole runs of, and the
        // next stage's loads wait in the registers of the cube's many units. On an R9700 (2048
        // queries last first, 24/4 heads, head dim 256), against two heads by two planes of the
        // boxes above: 2.92 against 5.87 ms over 2048 keys and then 4096 in `bf16`, and 1.75 over
        // an `e4m3` cache.
        let held_query = Self {
            heads: count(8),
            planes_along_queries: count(4),
            pipelining: Pipelining::DOUBLE,
            layout: StageLayout::PaddedRows,
            ..with(
                PlaneFragmentDualContractMicrokernelSettings {
                    seq_kv: NonZeroUsize::MIN,
                    ..plane
                }
                .querying(LhsHolder::Registers)
                .along(CacheLines::AlongSteps),
            )
        };
        // Compact pipelined boxes (1 to 2 heads, 1 to 4 planes along queries) for wide head dims
        // (e.g. `head_dim = 256` and `512` within `99 KiB` of shared memory): wider 4×2 boxes
        // exceed shared memory when double-buffered, so smaller query tiles leave room for two or
        // three swizzled/padded stages in flight. At `head_dim = 256`, holding Q in registers
        // drops Q staging to zero while keeping Q+O registers (64+128) under 255/thread.
        let compact_pipelined = [
            // d=256 and d=512 staged-Q double/triple-buffered boxes (99 KiB SMEM budget).
            (2, 2, 4, Pipelining::DOUBLE, StageLayout::SwizzledBlocks),
            (1, 4, 4, Pipelining::DOUBLE, StageLayout::SwizzledBlocks),
            (1, 2, 4, Pipelining::DOUBLE, StageLayout::SwizzledBlocks),
            (2, 1, 4, Pipelining::DOUBLE, StageLayout::SwizzledBlocks),
            (1, 4, 2, Pipelining::DOUBLE, StageLayout::SwizzledBlocks),
            (1, 2, 2, Pipelining::DOUBLE, StageLayout::SwizzledBlocks),
            (2, 1, 2, Pipelining::DOUBLE, StageLayout::SwizzledBlocks),
            (1, 1, 2, Pipelining::DOUBLE, StageLayout::SwizzledBlocks),
            (1, 2, 2, Pipelining::DOUBLE, StageLayout::PaddedBlocks),
            (1, 2, 2, Pipelining::TRIPLE, StageLayout::SwizzledBlocks),
            (1, 4, 1, Pipelining::DOUBLE, StageLayout::SwizzledBlocks),
            (2, 2, 1, Pipelining::DOUBLE, StageLayout::SwizzledBlocks),
            (1, 2, 1, Pipelining::DOUBLE, StageLayout::SwizzledBlocks),
            (1, 2, 1, Pipelining::TRIPLE, StageLayout::SwizzledBlocks),
            (1, 2, 4, Pipelining::SINGLE, StageLayout::SwizzledBlocks),
            (1, 1, 4, Pipelining::SINGLE, StageLayout::SwizzledBlocks),
        ]
        .map(
            |(heads, planes_along_queries, seq_kv, pipelining, layout)| Self {
                heads: count(heads),
                planes_along_queries: count(planes_along_queries),
                pipelining,
                layout,
                ..fragments(1, seq_kv)
            },
        );
        let compact_held_query_pipelined = [
            (4, 2, 4, Pipelining::DOUBLE, StageLayout::SwizzledBlocks),
            (2, 4, 4, Pipelining::DOUBLE, StageLayout::SwizzledBlocks),
            (4, 2, 4, Pipelining::DOUBLE, StageLayout::PaddedBlocks),
            (2, 2, 4, Pipelining::DOUBLE, StageLayout::SwizzledBlocks),
            (1, 4, 4, Pipelining::DOUBLE, StageLayout::SwizzledBlocks),
            (4, 2, 2, Pipelining::DOUBLE, StageLayout::SwizzledBlocks),
            (4, 2, 2, Pipelining::TRIPLE, StageLayout::SwizzledBlocks),
            (2, 2, 6, Pipelining::DOUBLE, StageLayout::SwizzledBlocks),
            (4, 2, 6, Pipelining::DOUBLE, StageLayout::SwizzledBlocks),
        ]
        .map(
            |(heads, planes_along_queries, seq_kv, pipelining, layout)| Self {
                heads: count(heads),
                planes_along_queries: count(planes_along_queries),
                pipelining,
                layout,
                ..with(
                    PlaneFragmentDualContractMicrokernelSettings {
                        seq_q: NonZeroUsize::MIN,
                        seq_kv: count(seq_kv),
                        ..plane
                    }
                    .querying(LhsHolder::Registers),
                )
            },
        );
        // Value-dim split boxes for wide head dims (e.g. `head_dim = val_dim = 512`, where a
        // single plane's `f32` `16 × 512` accumulator needs 256 regs/thread > 255): splitting `DV`
        // across 2 (or 4) planes cuts each plane's output accumulator to 128 (or 64) regs/thread
        // while sharing the staged Q, K, and V tiles within the cube.
        let compact_split_values = [
            (1, 2, 2, 2, Pipelining::DOUBLE, StageLayout::SwizzledBlocks),
            (2, 1, 2, 2, Pipelining::DOUBLE, StageLayout::SwizzledBlocks),
            (1, 1, 2, 2, Pipelining::DOUBLE, StageLayout::SwizzledBlocks),
            (1, 2, 2, 2, Pipelining::DOUBLE, StageLayout::PaddedBlocks),
            (1, 4, 2, 1, Pipelining::DOUBLE, StageLayout::SwizzledBlocks),
            (2, 2, 2, 1, Pipelining::DOUBLE, StageLayout::SwizzledBlocks),
            (1, 2, 2, 1, Pipelining::DOUBLE, StageLayout::SwizzledBlocks),
            (1, 2, 2, 1, Pipelining::TRIPLE, StageLayout::SwizzledBlocks),
            (1, 2, 2, 4, Pipelining::SINGLE, StageLayout::SwizzledBlocks),
            (1, 1, 2, 4, Pipelining::SINGLE, StageLayout::SwizzledBlocks),
            (1, 2, 4, 2, Pipelining::DOUBLE, StageLayout::SwizzledBlocks),
            (1, 1, 4, 2, Pipelining::DOUBLE, StageLayout::SwizzledBlocks),
            (1, 2, 4, 1, Pipelining::DOUBLE, StageLayout::SwizzledBlocks),
        ]
        .map(
            |(heads, planes_along_queries, planes_along_values, seq_kv, pipelining, layout)| Self {
                heads: count(heads),
                planes_along_queries: count(planes_along_queries),
                planes_along_values: count(planes_along_values),
                pipelining,
                layout,
                ..fragments(1, seq_kv)
            },
        );
        // Compact query-in-registers boxes (4 to 16 planes per cube) for tight shared-memory
        // budgets at large head dims (e.g. `head_dim = 256` within `32 KiB`): holding Q in
        // registers eliminates Q staging so K/V stages hold 4 fragments along keys (`32` keys per
        // step on `8 × 8 × 8` units) in a single strided stage (`32 KiB`).
        let compact_held_query =
            [(4, 2), (2, 4), (4, 4), (4, 1), (2, 2)].map(|(heads, planes_along_queries)| Self {
                heads: count(heads),
                planes_along_queries: count(planes_along_queries),
                pipelining: Pipelining::SINGLE,
                layout: StageLayout::Strided,
                ..with(
                    PlaneFragmentDualContractMicrokernelSettings {
                        seq_kv: count(4),
                        ..plane
                    }
                    .querying(LhsHolder::Registers)
                    .along(CacheLines::AsStored),
                )
            });
        // Register-held-query single-query decode boxes over swizzled `(1, 8)` and compact `(1, 4)`
        // stages across single-key-plane (`planes_along_keys == 1`) and intra-cube split-keys
        // (`planes_along_keys ∈ {2, 4}`) layouts with `planes_along_values ∈ {1, 2, 4}`: zero
        // global workspace, zero arrival atomics, and full-width vectorized output writes when
        // `batch * kv_heads` already fills the device without splitting keys across cubes.
        let decode_held_query = [
            (8, 1, 1, 1, Pipelining::SINGLE),
            (8, 1, 1, 1, Pipelining::DOUBLE),
            (8, 1, 1, 2, Pipelining::SINGLE),
            (8, 1, 1, 2, Pipelining::DOUBLE),
            (8, 1, 1, 2, Pipelining::TRIPLE),
            (8, 1, 1, 4, Pipelining::SINGLE),
            (8, 1, 1, 4, Pipelining::DOUBLE),
            (8, 1, 1, 4, Pipelining::TRIPLE),
            (8, 4, 1, 1, Pipelining::SINGLE),
            (8, 4, 1, 1, Pipelining::DOUBLE),
            (8, 4, 1, 2, Pipelining::SINGLE),
            (8, 4, 1, 2, Pipelining::DOUBLE),
            (4, 4, 1, 1, Pipelining::SINGLE),
            (4, 4, 1, 1, Pipelining::DOUBLE),
            (4, 4, 1, 2, Pipelining::SINGLE),
            (4, 4, 1, 2, Pipelining::DOUBLE),
            (4, 1, 1, 1, Pipelining::DOUBLE),
            (4, 1, 1, 2, Pipelining::DOUBLE),
            (4, 1, 1, 2, Pipelining::TRIPLE),
            (4, 1, 1, 4, Pipelining::SINGLE),
            (4, 1, 1, 4, Pipelining::DOUBLE),
            (4, 1, 1, 4, Pipelining::TRIPLE),
            (4, 1, 2, 1, Pipelining::DOUBLE),
            (4, 1, 2, 2, Pipelining::SINGLE),
            (4, 1, 2, 2, Pipelining::DOUBLE),
            (4, 1, 2, 2, Pipelining::TRIPLE),
            (4, 1, 2, 4, Pipelining::SINGLE),
            (4, 1, 2, 4, Pipelining::DOUBLE),
            (4, 1, 4, 1, Pipelining::DOUBLE),
            (4, 1, 4, 2, Pipelining::SINGLE),
            (4, 1, 4, 2, Pipelining::DOUBLE),
            (8, 1, 2, 2, Pipelining::SINGLE),
            (8, 1, 2, 2, Pipelining::DOUBLE),
            (8, 1, 2, 4, Pipelining::SINGLE),
        ]
        .map(
            |(seq_kv, heads, planes_along_keys, planes_along_values, pipelining)| Self {
                heads: count(heads),
                planes_along_queries: count(1),
                planes_along_keys: count(planes_along_keys),
                planes_along_values: count(planes_along_values),
                pipelining,
                layout: StageLayout::SwizzledBlocks,
                ..with(
                    PlaneFragmentDualContractMicrokernelSettings::fragments(1, seq_kv)
                        .querying(LhsHolder::Registers)
                        .along(CacheLines::AsStored),
                )
            },
        );
        // Each with its fragments loaded ahead ([`FRAGMENTS_AHEAD`]). On a Radeon 8060S
        // (Qwen3-0.6B's prompt of 2048, 16/8 heads, head dim 128), the lead two stages in flight
        // went from 35 spilled registers and 4.15 ms to none and 3.19 ms with no step ahead;
        // swizzled, from 33 and 2.65 ms to none and 2.34 ms with one step ahead. A setting that
        // spilled nothing ran as fast or slower.
        let fragments_ahead = pipelined_lead
            .into_iter()
            .chain(layouts)
            .flat_map(|settings| {
                FRAGMENTS_AHEAD.map(|fragments| Self {
                    pipelining: settings.pipelining.with_fragments(fragments),
                    ..settings
                })
            });
        // Planes that hold fewer registers, for a device whose units run out of them: one head a
        // cube over two and eight planes along its queries in padded rows, the four small planes
        // reading their score through windows rather than holding it, and the lead and the four
        // small planes with the values along the keys, which a fragment loads whole runs of
        // rather than one value at a time. On a Radeon 8060S (2048 packed queries over 65536 keys,
        // 16/8 heads, head dim 128, `f16`, last first), one head by four planes reading its score
        // through windows is the fastest setting, 2.29 ms, and holds its registers; one head by
        // two planes, and the lead with the values along the keys, spill there.
        let one_head_planes = [2, 8].map(|planes| Self {
            heads: count(1),
            planes_along_queries: count(planes),
            layout: StageLayout::PaddedRows,
            ..lead
        });
        let windowed_small_planes = four_small_planes.map(|small| Self {
            plane: plane.held_in(ScoreHolder::Window),
            ..small
        });
        let values_along_keys =
            [lead, four_small_planes[0], four_small_planes[1]].map(|listed| Self {
                plane: plane.along(CacheLines::AlongSteps),
                ..listed
            });
        // Single-buffered swizzled multi-head `(2, 2)` and `(2, 4)` boxes: holding the query in
        // registers removes query shared memory and avoids register prefetch pressure on devices
        // without an asynchronous copy engine, keeping more cubes resident per worker while all
        // heads of a group share each KV stage.
        let single_held_query_blocks = [
            (2, 2, 4, 1, LhsHolder::Registers),
            (2, 2, 2, 2, LhsHolder::Registers),
            (2, 4, 4, 1, LhsHolder::Registers),
            (2, 2, 4, 1, LhsHolder::Stage),
        ]
        .map(|(rows, keys, heads, planes_along_queries, query)| Self {
            heads: count(heads),
            planes_along_queries: count(planes_along_queries),
            pipelining: Pipelining::SINGLE,
            layout: StageLayout::SwizzledBlocks,
            ..with(
                PlaneFragmentDualContractMicrokernelSettings::fragments(rows, keys)
                    .querying(query)
                    .along(CacheLines::AsStored),
            )
        });
        [lead, fragments(2, 2), fragments(2, 4)]
            .into_iter()
            .chain(wide)
            .chain(heads)
            .chain(split)
            .chain(pipelined_lead)
            .chain(layouts)
            .chain([whole])
            .chain(along_keys)
            .chain(swizzled)
            .chain([swizzled_split, four_planes_split])
            .chain(copied)
            .chain(eight_warps)
            .chain(pipelined)
            .chain(four_small_planes)
            .chain(compact_pipelined)
            .chain(compact_held_query_pipelined)
            .chain(compact_split_values)
            .chain([held_query])
            .chain(compact_held_query)
            .chain(single_held_query_blocks)
            .chain(decode_held_query)
            .chain(fragments_ahead)
            .chain(one_head_planes)
            .chain(windowed_small_planes)
            .chain(values_along_keys)
            .fold(Vec::new(), Self::push_unique)
    }
}

impl core::fmt::Display for CubeStagedDualContractMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "{} heads={} planes_along_queries={} planes_along_keys={}",
            self.plane, self.heads, self.planes_along_queries, self.planes_along_keys
        )?;
        if self.planes_along_values.get() > 1 {
            write!(f, " planes_along_values={}", self.planes_along_values)?;
        }
        write!(f, "{}{}", self.pipelining, self.layout)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `push_unique` appends an item that is not yet in the list.
    #[test]
    fn push_unique_appends_unseen_item() {
        let listed = CubeStagedDualContractMicrokernelSettings::push_unique(vec![1usize, 2], 3);
        assert_eq!(listed, vec![1, 2, 3]);
    }

    /// `push_unique` skips an item already present without altering existing order.
    #[test]
    fn push_unique_skips_duplicate_preserving_order() {
        let listed = CubeStagedDualContractMicrokernelSettings::push_unique(vec![3usize, 1, 2], 1);
        assert_eq!(listed, vec![3, 1, 2]);
    }

    /// `Display` omits `planes_along_values` when 1 and prints it when greater than 1.
    #[test]
    fn display_includes_planes_along_values_only_above_one() {
        let lead = CubeStagedDualContractMicrokernelSettings::DEFAULT;
        assert!(!lead.to_string().contains("planes_along_values"));
        let split = CubeStagedDualContractMicrokernelSettings {
            planes_along_values: NonZeroUsize::new(2).unwrap(),
            ..lead
        };
        assert!(split.to_string().contains("planes_along_values=2"));
    }

    /// `is_decode_held_query` matches all thirty-four single-query register-held-query swizzled
    /// `(1, 8)` and `(1, 4)` boxes (including triple-buffered and intra-cube split-keys layouts)
    /// listed on manual-MMA hardware and rejects prefill settings.
    #[test]
    fn is_decode_held_query_matches_decode_settings_on_manual_mma() {
        use cubecl::features::MmaConfig;
        use cubecl::ir::{ElemType, FloatKind};
        use cubek_std::devices;

        const F16: ElemType = ElemType::Float(FloatKind::F16);
        const F32: ElemType = ElemType::Float(FloatKind::F32);
        let hw = devices::offering_mma(
            devices::without_matrix_instructions(devices::strix_halo()),
            [MmaConfig {
                a_type: F16,
                b_type: F16,
                cd_type: F32,
                m: 16,
                n: 8,
                k: 16,
            }],
        );
        let listed = CubeStagedDualContractMicrokernelSettings::DEFAULT.listed(&hw);
        let matched: Vec<(usize, usize, usize, usize, Pipelining)> = listed
            .iter()
            .filter(|s| s.is_decode_held_query())
            .map(|s| {
                (
                    s.plane.seq_kv.get(),
                    s.heads.get(),
                    s.planes_along_keys.get(),
                    s.planes_along_values.get(),
                    s.pipelining,
                )
            })
            .collect();
        assert_eq!(
            matched,
            vec![
                (8, 1, 1, 1, Pipelining::SINGLE),
                (8, 1, 1, 1, Pipelining::DOUBLE),
                (8, 1, 1, 2, Pipelining::SINGLE),
                (8, 1, 1, 2, Pipelining::DOUBLE),
                (8, 1, 1, 2, Pipelining::TRIPLE),
                (8, 1, 1, 4, Pipelining::SINGLE),
                (8, 1, 1, 4, Pipelining::DOUBLE),
                (8, 1, 1, 4, Pipelining::TRIPLE),
                (8, 4, 1, 1, Pipelining::SINGLE),
                (8, 4, 1, 1, Pipelining::DOUBLE),
                (8, 4, 1, 2, Pipelining::SINGLE),
                (8, 4, 1, 2, Pipelining::DOUBLE),
                (4, 4, 1, 1, Pipelining::SINGLE),
                (4, 4, 1, 1, Pipelining::DOUBLE),
                (4, 4, 1, 2, Pipelining::SINGLE),
                (4, 4, 1, 2, Pipelining::DOUBLE),
                (4, 1, 1, 1, Pipelining::DOUBLE),
                (4, 1, 1, 2, Pipelining::DOUBLE),
                (4, 1, 1, 2, Pipelining::TRIPLE),
                (4, 1, 1, 4, Pipelining::SINGLE),
                (4, 1, 1, 4, Pipelining::DOUBLE),
                (4, 1, 1, 4, Pipelining::TRIPLE),
                (4, 1, 2, 1, Pipelining::DOUBLE),
                (4, 1, 2, 2, Pipelining::SINGLE),
                (4, 1, 2, 2, Pipelining::DOUBLE),
                (4, 1, 2, 2, Pipelining::TRIPLE),
                (4, 1, 2, 4, Pipelining::SINGLE),
                (4, 1, 2, 4, Pipelining::DOUBLE),
                (4, 1, 4, 1, Pipelining::DOUBLE),
                (4, 1, 4, 2, Pipelining::SINGLE),
                (4, 1, 4, 2, Pipelining::DOUBLE),
                (8, 1, 2, 2, Pipelining::SINGLE),
                (8, 1, 2, 2, Pipelining::DOUBLE),
                (8, 1, 2, 4, Pipelining::SINGLE),
            ]
        );
        assert!(!CubeStagedDualContractMicrokernelSettings::DEFAULT.is_decode_held_query());
        let windowed_decode = CubeStagedDualContractMicrokernelSettings {
            plane: listed
                .iter()
                .find(|s| s.is_decode_held_query())
                .expect("at least one decode setting")
                .plane
                .held_in(ScoreHolder::Window),
            ..listed
                .iter()
                .copied()
                .find(|s| s.is_decode_held_query())
                .expect("at least one decode setting")
        };
        assert!(!windowed_decode.is_decode_held_query());
    }
}
