use crate::attention::CacheLines;
use crate::attention::cube::CubePlaneLayout;
use crate::attention::plane::{
    PlaneFragmentAttentionMicrokernel, PlaneFragmentAttentionMicrokernelSettings, QueryHolder,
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
///
/// # Assumptions
///
/// - Any `hw` passed to [`listed`](Self::listed) accurately reports the target device's
///   matrix-instruction capabilities and `max_shared_memory_size`.
///
/// # Guarantees
///
/// - [`listed`](Self::listed) yields each setting at most once and retains only settings whose
///   stage layout, query holder, and `val_dim` split `hw` supports as named.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedAttentionMicrokernelSettings {
    pub plane: PlaneFragmentAttentionMicrokernelSettings,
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

impl CubeStagedAttentionMicrokernelSettings {
    /// The lead over plane fragments: a fragment of rows and one of keys a plane, four heads a
    /// cube, what a cube holds for a head dim of 128 in `f32` within 32 KiB of shared memory, its
    /// stages in padded rows: a row a chunk longer puts the rows a fragment reads together in
    /// other banks.
    pub const DEFAULT: Self = Self {
        plane: PlaneFragmentAttentionMicrokernelSettings::fragments(1, 1),
        heads: NonZeroUsize::new(4).unwrap(),
        planes_along_queries: NonZeroUsize::new(1).unwrap(),
        planes_along_keys: NonZeroUsize::new(1).unwrap(),
        planes_along_values: NonZeroUsize::new(1).unwrap(),
        pipelining: Pipelining::SINGLE,
        layout: StageLayout::PaddedRows,
    };

    /// The cube's settings worth trying on `hw`, this lead first.
    pub fn listed(self, hw: &Hardware) -> Vec<Self> {
        let mut listed = Self::fragments_listed(self, self.plane);
        if Self::needs_compact_stages(hw) {
            listed = listed
                .into_iter()
                .chain(Self::compact_split_value_settings(self.plane))
                .chain(Self::compact_decode_held_query_settings())
                .fold(Vec::new(), Self::push_unique);
        }
        listed
            .into_iter()
            .filter(|settings| settings.supported_as_named(hw))
            .collect()
    }

    /// Whether these settings target single-query decode with a register-held query over swizzled
    /// `(1, 1)`, `(1, 2)`, `(1, 4)`, or `(1, 8)` stages (`planes_along_queries == 1`,
    /// `planes_along_keys == 1`).
    pub fn is_decode_held_query(&self) -> bool {
        self.plane.query == QueryHolder::Registers
            && self.plane.seq_q.get() == 1
            && matches!(self.plane.seq_kv.get(), 1 | 2 | 4 | 8)
            && self.plane.value_lines == CacheLines::AsStored
            && self.planes_along_queries.get() == 1
            && self.planes_along_keys.get() == 1
            && self.layout == StageLayout::SwizzledBlocks
    }
}

impl CubeStagedAttentionMicrokernelSettings {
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

    /// Why a cube declines splitting both keys and values across planes at once.
    pub(crate) const SPLIT_KEYS_AND_VALUES: &str = "planes that split the value dim hold all keys \
         of their rows in one plane (planes_along_keys == 1)";

    /// Why a cube at these settings may find no candidate: the planes that split the keys, where
    /// they cannot merge whatever the item; both causes where the item's group decides whether
    /// their heads share slots; else the plane fragments' reason.
    pub(crate) fn decline(&self) -> &'static str {
        let merges = self.planes_along_keys.get() > 1;
        let splits_values = self.planes_along_values.get() > 1;
        let along_queries = self.planes_along_queries.get() > 1;
        if merges && splits_values {
            return Self::SPLIT_KEYS_AND_VALUES;
        }
        match (
            merges,
            along_queries,
            self.plane.score,
            self.heads.get() > 1,
        ) {
            (true, true, _, _) => Self::ROW_GROUPS_SHARE_SLOTS,
            (true, false, ScoreHolder::Fragments, _) => {
                PlaneFragmentAttentionMicrokernel::MERGED_ROWS_UNSERVED
            }
            (true, false, ScoreHolder::Window, true) => Self::SPLIT_KEYS_ON_ONE_HEAD,
            _ => PlaneFragmentAttentionMicrokernel::DECLINE,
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
        self.plane.query == QueryHolder::Stage || manual_mma(hw).next().is_some()
    }

    /// Whether a plane on `hw` can split `val_dim` across planes: splitting requires keeping the
    /// score in manual-MMA fragments (`ScoreHolder::Fragments`) so each `DV` plane owns independent
    /// score registers without colliding in a shared `[G, Q, S]` score window.
    pub(crate) fn splits_values_as_named(&self, hw: &Hardware) -> bool {
        self.planes_along_values.get() == 1 || manual_mma(hw).next().is_some()
    }

    /// Whether `hw` supports the stage layout, query holder, and `val_dim` split these settings
    /// name ([`laid_as_named`](Self::laid_as_named), [`held_as_named`](Self::held_as_named),
    /// [`splits_values_as_named`](Self::splits_values_as_named)).
    pub(crate) fn supported_as_named(&self, hw: &Hardware) -> bool {
        self.laid_as_named(hw) && self.held_as_named(hw) && self.splits_values_as_named(hw)
    }

    /// Append `item` to `listed` unless `listed` already contains an equal entry.
    pub(crate) fn push_unique<T: PartialEq>(mut listed: Vec<T>, item: T) -> Vec<T> {
        if !listed.contains(&item) {
            listed.push(item);
        }
        listed
    }

    /// Whether a four-fragment wide-head (`512`) K+V stage sized to `hw`'s widest manual MMA `n`
    /// dimension fills or exceeds `hw`'s `max_shared_memory_size`, requiring smaller
    /// `seq_kv ∈ {1, 2}` stages with split `val_dim`.
    ///
    /// Computes `4 * max_mma_n * (2 * 512) * 2` bytes (four key fragments of `max_mma_n` rows
    /// each, across both K and V at `512` elements of 2-byte storage) and compares against
    /// `hw.properties.hardware.max_shared_memory_size`.
    pub(crate) fn needs_compact_stages(hw: &Hardware) -> bool {
        const WIDE_HEAD_DIM_COUNT: usize = 512;
        const WIDE_STAGE_FRAGMENT_COUNT: usize = 4;
        const KV_SIDE_COUNT: usize = 2;
        const WIDE_STAGE_ELEMENT_BYTES: usize = 2;
        let max_mma_n = manual_mma(hw)
            .map(|config| config.n as usize)
            .max()
            .unwrap_or(0);
        let four_fragment_bytes = WIDE_STAGE_FRAGMENT_COUNT
            * max_mma_n
            * (KV_SIDE_COUNT * WIDE_HEAD_DIM_COUNT)
            * WIDE_STAGE_ELEMENT_BYTES;
        max_mma_n > 0 && four_fragment_bytes >= hw.properties.hardware.max_shared_memory_size
    }

    /// Single-query register-held-query decode boxes with `seq_kv ∈ {1, 2}` and
    /// `planes_along_values ∈ {2, 4}` for compact shared-memory budgets at wide head dims
    /// (`head_dim = val_dim = 512`): zero query staging and halved/quartered output accumulators
    /// keep `e4m3` and 16-bit stages within tight shared memory.
    pub(crate) fn compact_decode_held_query_settings() -> [Self; 8] {
        let count = |count: usize| NonZeroUsize::new(count).unwrap();
        [
            (2, 2, Pipelining::SINGLE),
            (2, 2, Pipelining::DOUBLE),
            (2, 4, Pipelining::SINGLE),
            (2, 4, Pipelining::DOUBLE),
            (1, 2, Pipelining::SINGLE),
            (1, 2, Pipelining::DOUBLE),
            (1, 4, Pipelining::SINGLE),
            (1, 4, Pipelining::DOUBLE),
        ]
        .map(|(seq_kv, planes_along_values, pipelining)| Self {
            plane: PlaneFragmentAttentionMicrokernelSettings::fragments(1, seq_kv)
                .querying(QueryHolder::Registers)
                .along(CacheLines::AsStored),
            heads: NonZeroUsize::MIN,
            planes_along_queries: NonZeroUsize::MIN,
            planes_along_keys: NonZeroUsize::MIN,
            planes_along_values: count(planes_along_values),
            pipelining,
            layout: StageLayout::SwizzledBlocks,
        })
    }

    /// Multi-query register-held-query split-value boxes (`seq_kv ∈ {1, 2}`,
    /// `planes_along_values ∈ {2, 4}`) for compact shared-memory budgets at wide head dims
    /// (`head_dim = val_dim = 512`): keeps staged K+V within tight shared memory while halving or
    /// quartering each plane's `f32` output accumulator registers.
    fn compact_split_value_settings(plane: PlaneFragmentAttentionMicrokernelSettings) -> Vec<Self> {
        let count = |count: usize| NonZeroUsize::new(count).unwrap();
        let make = |(
            heads,
            planes_along_queries,
            planes_along_values,
            seq_kv,
            pipelining,
            values,
            layout,
        )| Self {
            plane: PlaneFragmentAttentionMicrokernelSettings {
                seq_q: NonZeroUsize::MIN,
                seq_kv: count(seq_kv),
                score: ScoreHolder::Fragments,
                ..plane
            }
            .querying(QueryHolder::Registers)
            .along(values),
            heads: count(heads),
            planes_along_queries: count(planes_along_queries),
            planes_along_keys: NonZeroUsize::MIN,
            planes_along_values: count(planes_along_values),
            pipelining,
            layout,
        };
        [
            (
                8,
                2,
                2,
                2,
                Pipelining::SINGLE,
                CacheLines::AsStored,
                StageLayout::SwizzledBlocks,
            ),
            (
                8,
                2,
                2,
                1,
                Pipelining::DOUBLE,
                CacheLines::AsStored,
                StageLayout::SwizzledBlocks,
            ),
            (
                4,
                2,
                2,
                2,
                Pipelining::SINGLE,
                CacheLines::AsStored,
                StageLayout::SwizzledBlocks,
            ),
            (
                4,
                2,
                2,
                1,
                Pipelining::DOUBLE,
                CacheLines::AsStored,
                StageLayout::SwizzledBlocks,
            ),
            (
                4,
                2,
                4,
                2,
                Pipelining::SINGLE,
                CacheLines::AsStored,
                StageLayout::SwizzledBlocks,
            ),
            (
                4,
                2,
                4,
                1,
                Pipelining::DOUBLE,
                CacheLines::AsStored,
                StageLayout::SwizzledBlocks,
            ),
            (
                2,
                2,
                4,
                2,
                Pipelining::SINGLE,
                CacheLines::AsStored,
                StageLayout::SwizzledBlocks,
            ),
            (
                2,
                2,
                4,
                1,
                Pipelining::DOUBLE,
                CacheLines::AsStored,
                StageLayout::SwizzledBlocks,
            ),
            (
                2,
                4,
                2,
                2,
                Pipelining::SINGLE,
                CacheLines::AsStored,
                StageLayout::SwizzledBlocks,
            ),
            (
                2,
                4,
                2,
                1,
                Pipelining::DOUBLE,
                CacheLines::AsStored,
                StageLayout::SwizzledBlocks,
            ),
            (
                1,
                4,
                4,
                2,
                Pipelining::SINGLE,
                CacheLines::AsStored,
                StageLayout::SwizzledBlocks,
            ),
            (
                1,
                4,
                4,
                1,
                Pipelining::DOUBLE,
                CacheLines::AsStored,
                StageLayout::SwizzledBlocks,
            ),
            (
                1,
                4,
                2,
                2,
                Pipelining::DOUBLE,
                CacheLines::AsStored,
                StageLayout::SwizzledBlocks,
            ),
            (
                8,
                1,
                2,
                1,
                Pipelining::DOUBLE,
                CacheLines::AlongKeys,
                StageLayout::PaddedRows,
            ),
            (
                8,
                1,
                4,
                1,
                Pipelining::DOUBLE,
                CacheLines::AlongKeys,
                StageLayout::PaddedRows,
            ),
            (
                4,
                2,
                2,
                1,
                Pipelining::DOUBLE,
                CacheLines::AlongKeys,
                StageLayout::PaddedRows,
            ),
            (
                4,
                2,
                4,
                1,
                Pipelining::DOUBLE,
                CacheLines::AlongKeys,
                StageLayout::PaddedRows,
            ),
            (
                4,
                2,
                2,
                2,
                Pipelining::SINGLE,
                CacheLines::AlongKeys,
                StageLayout::PaddedRows,
            ),
            (
                4,
                2,
                4,
                2,
                Pipelining::SINGLE,
                CacheLines::AlongKeys,
                StageLayout::PaddedRows,
            ),
        ]
        .into_iter()
        .map(make)
        .collect()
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
    fn fragments_listed(lead: Self, plane: PlaneFragmentAttentionMicrokernelSettings) -> Vec<Self> {
        let count = |count: usize| NonZeroUsize::new(count).unwrap();
        let with = move |plane| Self { plane, ..lead };
        let fragments = move |rows: usize, keys: usize| {
            with(PlaneFragmentAttentionMicrokernelSettings {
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
            plane: PlaneFragmentAttentionMicrokernelSettings {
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
            plane: PlaneFragmentAttentionMicrokernelSettings {
                scratch: Scratch::WholeGrid,
                ..plane
            },
            ..lead
        };
        let wide = [8, 16].map(|keys| Self {
            plane: PlaneFragmentAttentionMicrokernelSettings {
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
        // 8192 and 1324 to 1085 over 32768, timed in one run.
        let pipelined = [
            (2, Pipelining::TRIPLE),
            (2, Pipelining::DOUBLE),
            (4, Pipelining::TRIPLE),
        ]
        .map(|(heads, pipelining)| Self {
            heads: count(heads),
            pipelining,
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
                PlaneFragmentAttentionMicrokernelSettings {
                    seq_kv: NonZeroUsize::MIN,
                    ..plane
                }
                .querying(QueryHolder::Registers)
                .along(CacheLines::AlongKeys),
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
                    PlaneFragmentAttentionMicrokernelSettings {
                        seq_q: NonZeroUsize::MIN,
                        seq_kv: count(seq_kv),
                        ..plane
                    }
                    .querying(QueryHolder::Registers),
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
                    PlaneFragmentAttentionMicrokernelSettings {
                        seq_kv: count(4),
                        ..plane
                    }
                    .querying(QueryHolder::Registers)
                    .along(CacheLines::AsStored),
                )
            });
        // Register-held-query single-query decode boxes over swizzled `(1, 8)` and compact `(1, 4)`
        // stages across one head (`planes_along_values ∈ {1, 2, 4}`) and four heads
        // (`planes_along_values ∈ {1, 2}`): zero workspace, zero arrival atomics, and full-width
        // output writes when batch * kv_heads already saturates the device without splitting keys
        // across cubes.
        let decode_held_query = [
            (8, 1, 1, Pipelining::SINGLE),
            (8, 1, 1, Pipelining::DOUBLE),
            (8, 1, 2, Pipelining::SINGLE),
            (8, 1, 2, Pipelining::DOUBLE),
            (8, 1, 4, Pipelining::SINGLE),
            (8, 1, 4, Pipelining::DOUBLE),
            (8, 4, 1, Pipelining::SINGLE),
            (8, 4, 1, Pipelining::DOUBLE),
            (8, 4, 2, Pipelining::SINGLE),
            (8, 4, 2, Pipelining::DOUBLE),
            (4, 4, 1, Pipelining::SINGLE),
            (4, 4, 1, Pipelining::DOUBLE),
            (4, 4, 2, Pipelining::SINGLE),
            (4, 4, 2, Pipelining::DOUBLE),
            (4, 1, 1, Pipelining::DOUBLE),
            (4, 1, 2, Pipelining::DOUBLE),
        ]
        .map(|(seq_kv, heads, planes_along_values, pipelining)| Self {
            heads: count(heads),
            planes_along_queries: count(1),
            planes_along_values: count(planes_along_values),
            pipelining,
            layout: StageLayout::SwizzledBlocks,
            ..with(
                PlaneFragmentAttentionMicrokernelSettings::fragments(1, seq_kv)
                    .querying(QueryHolder::Registers)
                    .along(CacheLines::AsStored),
            )
        });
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
                plane: plane.along(CacheLines::AlongKeys),
                ..listed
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
            .chain(decode_held_query)
            .chain(fragments_ahead)
            .chain(one_head_planes)
            .chain(windowed_small_planes)
            .chain(values_along_keys)
            .fold(Vec::new(), Self::push_unique)
    }
}

impl core::fmt::Display for CubeStagedAttentionMicrokernelSettings {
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
        let listed = CubeStagedAttentionMicrokernelSettings::push_unique(vec![1usize, 2], 3);
        assert_eq!(listed, vec![1, 2, 3]);
    }

    /// `push_unique` skips an item already present without altering existing order.
    #[test]
    fn push_unique_skips_duplicate_preserving_order() {
        let listed = CubeStagedAttentionMicrokernelSettings::push_unique(vec![3usize, 1, 2], 1);
        assert_eq!(listed, vec![3, 1, 2]);
    }

    /// `Display` omits `planes_along_values` when 1 and prints it when greater than 1.
    #[test]
    fn display_includes_planes_along_values_only_above_one() {
        let lead = CubeStagedAttentionMicrokernelSettings::DEFAULT;
        assert!(!lead.to_string().contains("planes_along_values"));
        let split = CubeStagedAttentionMicrokernelSettings {
            planes_along_values: NonZeroUsize::new(2).unwrap(),
            ..lead
        };
        assert!(split.to_string().contains("planes_along_values=2"));
    }

    fn large_smem_manual_mma_hardware() -> Hardware {
        use cubecl::features::MmaConfig;
        use cubecl::ir::{ElemType, FloatKind};
        use cubek_std::devices;

        const F16: ElemType = ElemType::Float(FloatKind::F16);
        const F32: ElemType = ElemType::Float(FloatKind::F32);
        devices::offering_mma(
            devices::without_matrix_instructions(devices::rtx_pro_6000()),
            [MmaConfig {
                a_type: F16,
                b_type: F16,
                cd_type: F32,
                m: 16,
                n: 8,
                k: 16,
            }],
        )
    }

    fn compact_smem_manual_mma_hardware() -> Hardware {
        use cubecl::features::MmaConfig;
        use cubecl::ir::{ElemType, FloatKind};
        use cubek_std::devices;

        const F16: ElemType = ElemType::Float(FloatKind::F16);
        const F32: ElemType = ElemType::Float(FloatKind::F32);
        devices::offering_mma(
            devices::without_matrix_instructions(devices::strix_halo()),
            [MmaConfig {
                a_type: F16,
                b_type: F16,
                cd_type: F32,
                m: 16,
                n: 16,
                k: 16,
            }],
        )
    }

    /// On large shared memory (`99 KiB`, `16×8×16` manual MMA), `needs_compact_stages` is false.
    #[test]
    fn needs_compact_stages_is_false_on_large_shared_memory() {
        let hw = large_smem_manual_mma_hardware();
        assert!(!CubeStagedAttentionMicrokernelSettings::needs_compact_stages(&hw));
    }

    /// On compact shared memory (`64 KiB`, `16×16×16` manual MMA), `needs_compact_stages` is true.
    #[test]
    fn needs_compact_stages_is_true_on_compact_shared_memory() {
        let hw = compact_smem_manual_mma_hardware();
        assert!(CubeStagedAttentionMicrokernelSettings::needs_compact_stages(&hw));
    }

    /// `DEFAULT` is not a single-query register-held-query decode setting.
    #[test]
    fn default_settings_are_not_decode_held_query() {
        assert!(!CubeStagedAttentionMicrokernelSettings::DEFAULT.is_decode_held_query());
    }

    /// On large shared-memory manual-MMA hardware, `is_decode_held_query` matches exactly the
    /// sixteen single-query register-held-query swizzled `(1, 8)` and `(1, 4)` boxes.
    #[test]
    fn is_decode_held_query_matches_sixteen_decode_settings_on_manual_mma() {
        let hw = large_smem_manual_mma_hardware();
        let listed = CubeStagedAttentionMicrokernelSettings::DEFAULT.listed(&hw);
        let matched: Vec<(usize, usize, usize, Pipelining)> = listed
            .iter()
            .filter(|s| s.is_decode_held_query())
            .map(|s| {
                (
                    s.plane.seq_kv.get(),
                    s.heads.get(),
                    s.planes_along_values.get(),
                    s.pipelining,
                )
            })
            .collect();
        assert_eq!(
            matched,
            vec![
                (8, 1, 1, Pipelining::SINGLE),
                (8, 1, 1, Pipelining::DOUBLE),
                (8, 1, 2, Pipelining::SINGLE),
                (8, 1, 2, Pipelining::DOUBLE),
                (8, 1, 4, Pipelining::SINGLE),
                (8, 1, 4, Pipelining::DOUBLE),
                (8, 4, 1, Pipelining::SINGLE),
                (8, 4, 1, Pipelining::DOUBLE),
                (8, 4, 2, Pipelining::SINGLE),
                (8, 4, 2, Pipelining::DOUBLE),
                (4, 4, 1, Pipelining::SINGLE),
                (4, 4, 1, Pipelining::DOUBLE),
                (4, 4, 2, Pipelining::SINGLE),
                (4, 4, 2, Pipelining::DOUBLE),
                (4, 1, 1, Pipelining::DOUBLE),
                (4, 1, 2, Pipelining::DOUBLE),
            ]
        );
    }

    /// On compact shared-memory hardware, `listed` emits every candidate at most once.
    #[test]
    fn compact_shared_memory_listed_contains_only_unique_settings() {
        let hw = compact_smem_manual_mma_hardware();
        let listed = CubeStagedAttentionMicrokernelSettings::DEFAULT.listed(&hw);
        for (index, settings) in listed.iter().enumerate() {
            assert!(
                !listed[..index].contains(settings),
                "{settings} is listed twice"
            );
        }
    }

    /// On compact shared-memory hardware, `listed` includes the eight single-query
    /// register-held-query `seq_kv ∈ {1, 2}`, `planes_along_values ∈ {2, 4}` decode boxes.
    #[test]
    fn compact_shared_memory_lists_compact_decode_held_query_boxes() {
        let hw = compact_smem_manual_mma_hardware();
        let listed = CubeStagedAttentionMicrokernelSettings::DEFAULT.listed(&hw);
        let compact_decode: Vec<(usize, usize, usize, Pipelining)> = listed
            .iter()
            .filter(|s| s.is_decode_held_query() && matches!(s.plane.seq_kv.get(), 1 | 2))
            .map(|s| {
                (
                    s.plane.seq_kv.get(),
                    s.heads.get(),
                    s.planes_along_values.get(),
                    s.pipelining,
                )
            })
            .collect();
        assert_eq!(
            compact_decode,
            vec![
                (2, 1, 2, Pipelining::SINGLE),
                (2, 1, 2, Pipelining::DOUBLE),
                (2, 1, 4, Pipelining::SINGLE),
                (2, 1, 4, Pipelining::DOUBLE),
                (1, 1, 2, Pipelining::SINGLE),
                (1, 1, 2, Pipelining::DOUBLE),
                (1, 1, 4, Pipelining::SINGLE),
                (1, 1, 4, Pipelining::DOUBLE),
            ]
        );
    }

    /// On compact shared-memory hardware, `listed` includes multi-query register-held-query
    /// split-value prefill boxes.
    #[test]
    fn compact_shared_memory_lists_compact_split_value_prefill_boxes() {
        let hw = compact_smem_manual_mma_hardware();
        let listed = CubeStagedAttentionMicrokernelSettings::DEFAULT.listed(&hw);
        assert!(listed.iter().any(|s| {
            s.plane.query == QueryHolder::Registers
                && s.planes_along_values.get() == 4
                && s.planes_along_queries.get() == 2
                && s.plane.seq_kv.get() == 2
        }));
    }

    /// Compact decode and split-value settings force `planes_along_keys == 1` and
    /// `ScoreHolder::Fragments` even when the lead specifies split keys or windowed scores.
    #[test]
    fn compact_settings_ignore_lead_key_planes_and_window_score() {
        let windowed_plane = PlaneFragmentAttentionMicrokernelSettings {
            score: ScoreHolder::Window,
            ..PlaneFragmentAttentionMicrokernelSettings::fragments(1, 1)
        };
        let split_values =
            CubeStagedAttentionMicrokernelSettings::compact_split_value_settings(windowed_plane);
        let decode = CubeStagedAttentionMicrokernelSettings::compact_decode_held_query_settings();
        assert!(
            split_values
                .into_iter()
                .chain(decode)
                .all(|s| s.planes_along_keys.get() == 1 && s.plane.score == ScoreHolder::Fragments)
        );
    }

    /// `supported_as_named` rejects swizzled, register-held-query, and split-value settings when
    /// `hw` offers no manual MMA, and accepts them when it does.
    #[test]
    fn supported_as_named_requires_manual_mma_for_manual_features() {
        use cubek_std::devices;

        let without_mma = devices::bare_strix_halo();
        let with_mma = compact_smem_manual_mma_hardware();
        let split_value =
            CubeStagedAttentionMicrokernelSettings::compact_decode_held_query_settings()[0];
        assert!(!split_value.supported_as_named(&without_mma));
        assert!(split_value.supported_as_named(&with_mma));
        assert!(CubeStagedAttentionMicrokernelSettings::DEFAULT.supported_as_named(&without_mma));
    }
}
