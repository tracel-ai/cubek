use crate::attention::CacheLines;
use crate::attention::cube::CubeAttentionPlaneSettings;
use crate::attention::plane::{
    PlaneFragmentAttentionMicrokernelSettings, PlaneShuffleAttentionMicrokernelSettings,
    QueryHolder, ScoreHolder,
};
use core::num::NonZeroUsize;
use cubecl::tile::Scratch;
use cubecl::tile::stage::Pipelining;
use cubek_std::microkernel::{FRAGMENTS_AHEAD, StageLayout};
use cubek_std::{Hardware, manual_mma};

/// The settings of the plane microkernel on each of its planes, the heads a cube holds and the
/// planes each head's queries and keys are laid over, and, where its planes read a stage, how the
/// cube holds its stages of keys and values: how many at once, where the next one waits, and how
/// each is laid out.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeAttentionMicrokernelSettings {
    pub plane: CubeAttentionPlaneSettings,
    /// Heads of the group one cube holds, which read the keys it stages.
    pub heads: NonZeroUsize,
    /// Planes along one head's queries.
    pub planes_along_queries: NonZeroUsize,
    /// Planes along the keys of the same rows, each taking its block of every stage.
    pub planes_along_keys: NonZeroUsize,
    /// Stages of keys and values in flight while its planes take one, that one included, and how
    /// its planes' products load their fragments out of them. Where each stage waits and the
    /// engine that fills it are the tile's.
    pub pipelining: Pipelining,
    /// How each of them is laid out in shared memory.
    pub layout: StageLayout,
}

impl CubeAttentionMicrokernelSettings {
    /// The lead over plane fragments: a fragment of rows and one of keys a plane, four heads a
    /// cube, what a cube holds for a head dim of 128 in `f32` within 32 KiB of shared memory, its
    /// stages in padded rows. A row a chunk longer puts the rows a fragment reads together in
    /// other banks: on a Radeon 8060S (2048 packed queries over 65536 keys, 16/8 heads, head dim
    /// 128, `f16`, last first), the lead takes 2.41 ms in padded rows against 3.79 ms strided.
    pub const FRAGMENT: Self = Self {
        plane: CubeAttentionPlaneSettings::Fragment(
            PlaneFragmentAttentionMicrokernelSettings::fragments(1, 1),
        ),
        heads: NonZeroUsize::new(4).unwrap(),
        planes_along_queries: NonZeroUsize::new(1).unwrap(),
        planes_along_keys: NonZeroUsize::new(1).unwrap(),
        pipelining: Pipelining::SINGLE,
        layout: StageLayout::PaddedRows,
    };

    /// The lead over plane shuffles: four planes of the plane shuffle's default splitting one
    /// head's keys, a cube's worth of planes on every box of rows, where the shuffle alone would
    /// leave a cube one plane.
    pub const SHUFFLE: Self = Self {
        plane: CubeAttentionPlaneSettings::Shuffle(
            PlaneShuffleAttentionMicrokernelSettings::DEFAULT,
        ),
        heads: NonZeroUsize::new(1).unwrap(),
        planes_along_queries: NonZeroUsize::new(1).unwrap(),
        planes_along_keys: NonZeroUsize::new(4).unwrap(),
        pipelining: Pipelining::SINGLE,
        layout: StageLayout::Strided,
    };

    /// The cube's settings worth trying on `hw` over planes of the kind this lead runs, the lead
    /// first: a cube's own knobs are worth different values over each plane microkernel, so its
    /// list is one for each. Only those whose planes lay their stages and hold their query as named
    /// ([`laid_as_named`](Self::laid_as_named), [`held_as_named`](Self::held_as_named)).
    pub fn listed(self, hw: &Hardware) -> Vec<Self> {
        let listed = match self.plane {
            CubeAttentionPlaneSettings::Fragment(plane) => Self::fragments_listed(self, plane),
            CubeAttentionPlaneSettings::Shuffle(plane) => Self::shuffles_listed(self, plane),
        };
        listed
            .into_iter()
            .filter(|settings| settings.laid_as_named(hw) && settings.held_as_named(hw))
            .collect()
    }

    /// Whether a plane on `hw` lays a stage as these settings name it. A swizzled stage is read
    /// swizzled only through the manual `mma`, which hands every row its own address; a cmma
    /// fragment reads a tile off a pointer and a stride, so the tile pads its rows instead
    /// ([`StageStorage::read_by`](cubecl::tile::StageStorage::read_by)), the stage another setting
    /// names. A device without the manual `mma` lists no swizzled stage, so a race times no
    /// kernel twice.
    pub fn laid_as_named(&self, hw: &Hardware) -> bool {
        self.layout != StageLayout::SwizzledBlocks || manual_mma(hw).next().is_some()
    }

    /// Whether a plane on `hw` holds its query where these settings name it: in registers it is the
    /// `A` of the manual `mma`, which a device that offers none declines.
    pub fn held_as_named(&self, hw: &Hardware) -> bool {
        !self.plane.holds_query() || manual_mma(hw).next().is_some()
    }
}

impl CubeAttentionMicrokernelSettings {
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
    /// dim deep; then the one-by-four box two stages in flight, over two and four heads; then eight planes a cube, four heads by two planes along their queries, on the boxes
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
        let with = move |plane| Self {
            plane: CubeAttentionPlaneSettings::Fragment(plane),
            ..lead
        };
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
            plane: CubeAttentionPlaneSettings::Fragment(
                PlaneFragmentAttentionMicrokernelSettings {
                    score: ScoreHolder::Window,
                    ..plane
                },
            ),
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
            plane: CubeAttentionPlaneSettings::Fragment(
                PlaneFragmentAttentionMicrokernelSettings {
                    scratch: Scratch::WholeGrid,
                    ..plane
                },
            ),
            ..lead
        };
        let wide = [8, 16].map(|keys| Self {
            plane: CubeAttentionPlaneSettings::Fragment(
                PlaneFragmentAttentionMicrokernelSettings {
                    seq_kv: count(keys),
                    ..plane
                },
            ),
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
            plane: CubeAttentionPlaneSettings::Fragment(plane.held_in(ScoreHolder::Window)),
            ..small
        });
        let values_along_keys =
            [lead, four_small_planes[0], four_small_planes[1]].map(|listed| Self {
                plane: CubeAttentionPlaneSettings::Fragment(plane.along(CacheLines::AlongKeys)),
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
            .chain([held_query])
            .chain(fragments_ahead)
            .chain(one_head_planes)
            .chain(windowed_small_planes)
            .chain(values_along_keys)
            .fold(Vec::new(), Self::push_unique)
    }

    /// A star off `lead`: two and eight planes along a head's keys, eight rows a plane,
    /// thirty-two units on a key, four keys in flight, four heads a cube, and two planes along a
    /// head's queries.
    fn shuffles_listed(lead: Self, plane: PlaneShuffleAttentionMicrokernelSettings) -> Vec<Self> {
        let count = |count: usize| NonZeroUsize::new(count).unwrap();
        let along_keys = [2, 8].map(|planes| Self {
            planes_along_keys: count(planes),
            ..lead
        });
        let with = |shuffle| Self {
            plane: CubeAttentionPlaneSettings::Shuffle(shuffle),
            ..lead
        };
        let rows = with(PlaneShuffleAttentionMicrokernelSettings {
            seq_q: count(8),
            ..plane
        });
        let units = with(PlaneShuffleAttentionMicrokernelSettings {
            units_per_key: count(32),
            ..plane
        });
        let in_flight = with(PlaneShuffleAttentionMicrokernelSettings {
            keys_in_flight: count(4),
            ..plane
        });
        let heads = Self {
            heads: count(4),
            ..lead
        };
        let split = Self {
            planes_along_queries: count(2),
            ..lead
        };
        [lead]
            .into_iter()
            .chain(along_keys)
            .chain([rows, units, in_flight, heads, split])
            .collect()
    }
}

impl core::fmt::Display for CubeAttentionMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "{} heads={} planes_along_queries={} planes_along_keys={}{}{}",
            self.plane,
            self.heads,
            self.planes_along_queries,
            self.planes_along_keys,
            self.pipelining,
            self.layout
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `push_unique` appends an item that is not yet in the list.
    #[test]
    fn push_unique_appends_unseen_item() {
        let listed = CubeAttentionMicrokernelSettings::push_unique(vec![1usize, 2], 3);
        assert_eq!(listed, vec![1, 2, 3]);
    }

    /// `push_unique` skips an item already present without altering existing order.
    #[test]
    fn push_unique_skips_duplicate_preserving_order() {
        let listed = CubeAttentionMicrokernelSettings::push_unique(vec![3usize, 1, 2], 1);
        assert_eq!(listed, vec![3, 1, 2]);
    }
}
