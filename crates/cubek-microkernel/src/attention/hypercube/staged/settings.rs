use crate::attention::CacheLines;
use crate::attention::cube::CubeStagedAttentionMicrokernelSettings;
use crate::attention::plane::{
    PlaneFragmentAttentionMicrokernelSettings, QueryHolder, ScoreHolder,
};
use core::num::NonZeroUsize;
use cubecl::tile::stage::Pipelining;
use cubek_std::Hardware;
use cubek_std::microkernel::StageLayout;

/// The settings of the staged cube every cube of the hypercube runs: its own walk of its run of the
/// keys is a cube's
/// ([`CubeStagedAttentionMicrokernel`](crate::attention::cube::CubeStagedAttentionMicrokernel)),
/// with every knob a cube has.
///
/// # Assumptions
///
/// - Any `hw` passed to [`listed`](Self::listed) or
///   [`last_arrival_listed`](Self::last_arrival_listed) accurately reports the target device's
///   matrix-instruction capabilities and `max_shared_memory_size`.
///
/// # Guarantees
///
/// - Every returned setting appears at most once and satisfies `laid_as_named`, `held_as_named`,
///   and `splits_values_as_named` on `hw`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HypercubeStagedAttentionMicrokernelSettings {
    pub cube: CubeStagedAttentionMicrokernelSettings,
}

impl HypercubeStagedAttentionMicrokernelSettings {
    /// The lead: the cube's plane fragments' default, a plane of one head a
    /// cube, its planes reading the score through their windows, what every device's fragments
    /// run.
    pub const DEFAULT: Self = Self {
        cube: CubeStagedAttentionMicrokernelSettings {
            plane: PlaneFragmentAttentionMicrokernelSettings {
                score: ScoreHolder::Window,
                ..PlaneFragmentAttentionMicrokernelSettings::fragments(1, 1)
            },
            heads: NonZeroUsize::MIN,
            planes_along_queries: NonZeroUsize::MIN,
            planes_along_keys: NonZeroUsize::MIN,
            planes_along_values: NonZeroUsize::MIN,
            pipelining: Pipelining::SINGLE,
            layout: StageLayout::Strided,
        },
    };

    /// The hypercube's settings worth trying on `hw`, this lead first.
    pub fn listed(self, hw: &Hardware) -> Vec<Self> {
        Self::fragments_listed(self, hw)
            .into_iter()
            .filter(|settings| settings.cube.supported_as_named(hw))
            .collect()
    }

    /// Decode-targeted settings for last-arrival fragment attention on `hw`, `self` first: the
    /// lead, then swizzled `(1, 8)` and compact `(1, 4)` register-held-query boxes across one,
    /// four, and eight heads and `planes_along_values ∈ {1, 2, 4}` (single- and double-buffered),
    /// plus `(1, 2)` and `(1, 1)` split-value boxes on devices whose shared memory cannot hold a
    /// four-fragment wide-head stage.
    pub fn last_arrival_listed(self, hw: &Hardware) -> Vec<Self> {
        Self::decode_listed(self, hw)
            .into_iter()
            .filter(|settings| settings.cube.supported_as_named(hw))
            .collect()
    }
}

impl HypercubeStagedAttentionMicrokernelSettings {
    /// Decode-targeted settings for last-arrival fragment attention: `lead`, then single- and
    /// double-buffered swizzled `(1, 8)` and compact `(1, 4)` register-held-query boxes over one,
    /// four, and eight heads, plus compact `(1, 2)` and `(1, 1)` split-value boxes when `hw`
    /// requires smaller stages at wide head dims.
    fn decode_listed(lead: Self, hw: &Hardware) -> Vec<Self> {
        let count = |count: usize| NonZeroUsize::new(count).unwrap();
        let cube = CubeStagedAttentionMicrokernelSettings::DEFAULT;
        let held_query = [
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
            (4, 8, 1, Pipelining::SINGLE),
            (4, 8, 1, Pipelining::DOUBLE),
            (4, 1, 1, Pipelining::DOUBLE),
            (4, 1, 2, Pipelining::DOUBLE),
            (4, 1, 4, Pipelining::SINGLE),
            (4, 1, 4, Pipelining::DOUBLE),
        ]
        .map(|(seq_kv, heads, planes_along_values, pipelining)| Self {
            cube: CubeStagedAttentionMicrokernelSettings {
                plane: PlaneFragmentAttentionMicrokernelSettings::fragments(1, seq_kv)
                    .querying(QueryHolder::Registers)
                    .along(CacheLines::AsStored),
                heads: count(heads),
                planes_along_queries: count(1),
                planes_along_values: count(planes_along_values),
                pipelining,
                layout: StageLayout::SwizzledBlocks,
                ..cube
            },
        });
        let compact = match CubeStagedAttentionMicrokernelSettings::needs_compact_stages(hw) {
            true => Self::compact_decode_settings(),
            false => Vec::new(),
        };
        [lead].into_iter().chain(held_query).chain(compact).fold(
            Vec::new(),
            CubeStagedAttentionMicrokernelSettings::push_unique,
        )
    }

    /// Its default, then:
    /// - swizzled fragment boxes `(1, 8)`, `(2, 4)`, and `(2, 8)` over one plane along queries;
    /// - the `(1, 8)` swizzled box split across two planes along queries;
    /// - double-buffered swizzled `(1, 4)` boxes over `2×4` and `4×2` heads by query planes;
    /// - a double-buffered swizzled `(1, 8)` box over four heads and two query planes;
    /// - single-buffered padded-row `(1, 1)` multi-head boxes over two and four heads;
    /// - register-held-query eight-head boxes over one, two, and four key fragments in padded rows
    ///   and swizzled blocks, plus single- and double-buffered swizzled `(1, 8)` boxes over one
    ///   head (`planes_along_values ∈ {1, 2, 4}`) and four heads;
    /// - when `hw` requires compact wide-head stages, `(1, 2)` and `(1, 1)` register-held-query
    ///   split-value boxes (`planes_along_values ∈ {2, 4}`) for single-query decode and multi-head
    ///   prefill.
    ///
    /// Every entry holds one plane along its run of keys and is listed at most once.
    fn fragments_listed(lead: Self, hw: &Hardware) -> Vec<Self> {
        let count = |count: usize| NonZeroUsize::new(count).unwrap();
        let cube = CubeStagedAttentionMicrokernelSettings::DEFAULT;
        let swizzled = [(1, 8), (2, 4), (2, 8)].map(|(rows, keys)| Self {
            cube: CubeStagedAttentionMicrokernelSettings {
                plane: PlaneFragmentAttentionMicrokernelSettings::fragments(rows, keys),
                layout: StageLayout::SwizzledBlocks,
                ..cube
            },
        });
        // A prompt of few heads leaves the device short of cubes. Two planes along the queries,
        // the keys split four ways across cubes, take Qwen3-0.6B's and Qwen3-1.7B's prompt of 512
        // on an RTX PRO 6000 to 43 µs, from the cube routine's 49 on the same planes and 74 on one.
        let split = Self {
            cube: CubeStagedAttentionMicrokernelSettings {
                planes_along_queries: count(2),
                ..swizzled[0].cube
            },
        };
        // A box of two or four heads on the one-by-four box, its stages on two slots the copy
        // engine fills: the cube routine's widest boxes, which fit beside a cube's partial once
        // the walk hands their stages on. Qwen3-8B's last 8k prompt chunk on an RTX PRO 6000
        // (32/8 heads, 512 queries over 8192 keys) takes 326 µs on four cubes a box, from the
        // cube routine's 406 on a cube a box, which leaves 60 of the device's 188 SMs idle.
        let (copied_rows, copied_keys) = (1, 4);
        let copied = [(2, 4), (4, 2)].map(|(heads, planes)| Self {
            cube: CubeStagedAttentionMicrokernelSettings {
                plane: PlaneFragmentAttentionMicrokernelSettings::fragments(
                    copied_rows,
                    copied_keys,
                ),
                heads: count(heads),
                planes_along_queries: count(planes),
                pipelining: Pipelining::DOUBLE,
                layout: StageLayout::SwizzledBlocks,
                ..cube
            },
        });
        // The cube routine's fastest box on a long prompt: one by eight over four heads and two
        // planes along their queries, two stages in flight.
        let (wide_rows, wide_keys) = (1, 8);
        let wide = Self {
            cube: CubeStagedAttentionMicrokernelSettings {
                plane: PlaneFragmentAttentionMicrokernelSettings::fragments(wide_rows, wide_keys),
                heads: count(4),
                planes_along_queries: count(2),
                pipelining: Pipelining::DOUBLE,
                layout: StageLayout::SwizzledBlocks,
                ..cube
            },
        };
        // Small-stage multi-head boxes in padded rows: fit 64 KiB and 32 KiB shared memory at
        // wide head dims and run on devices without manual MMA.
        let padded_multi_head =
            [(1, 1, 2, 1), (1, 1, 4, 1)].map(|(rows, keys, heads, planes)| Self {
                cube: CubeStagedAttentionMicrokernelSettings {
                    plane: PlaneFragmentAttentionMicrokernelSettings::fragments(rows, keys),
                    heads: count(heads),
                    planes_along_queries: count(planes),
                    layout: StageLayout::PaddedRows,
                    ..cube
                },
            });
        // Multi-head and multi-value-plane boxes holding their query in registers: zero query
        // shared memory so every head of a GQA group shares one staged KV read within 64 KiB
        // shared memory even at a head dim of 256, and splitting `DV` across 2 or 4 planes raises
        // occupancy within the same KV stage budget while halving or quartering output registers.
        let held_query_rows = 1;
        let held_query = [
            (
                1,
                8,
                1,
                1,
                Pipelining::DOUBLE,
                CacheLines::AlongKeys,
                StageLayout::PaddedRows,
            ),
            (
                2,
                8,
                1,
                1,
                Pipelining::DOUBLE,
                CacheLines::AlongKeys,
                StageLayout::PaddedRows,
            ),
            (
                4,
                8,
                1,
                1,
                Pipelining::SINGLE,
                CacheLines::AlongKeys,
                StageLayout::PaddedRows,
            ),
            (
                4,
                8,
                1,
                1,
                Pipelining::DOUBLE,
                CacheLines::AsStored,
                StageLayout::SwizzledBlocks,
            ),
            (
                8,
                1,
                1,
                1,
                Pipelining::SINGLE,
                CacheLines::AsStored,
                StageLayout::SwizzledBlocks,
            ),
            (
                8,
                1,
                1,
                1,
                Pipelining::DOUBLE,
                CacheLines::AsStored,
                StageLayout::SwizzledBlocks,
            ),
            (
                8,
                1,
                1,
                2,
                Pipelining::SINGLE,
                CacheLines::AsStored,
                StageLayout::SwizzledBlocks,
            ),
            (
                8,
                1,
                1,
                2,
                Pipelining::DOUBLE,
                CacheLines::AsStored,
                StageLayout::SwizzledBlocks,
            ),
            (
                8,
                1,
                1,
                4,
                Pipelining::SINGLE,
                CacheLines::AsStored,
                StageLayout::SwizzledBlocks,
            ),
            (
                8,
                1,
                1,
                4,
                Pipelining::DOUBLE,
                CacheLines::AsStored,
                StageLayout::SwizzledBlocks,
            ),
            (
                8,
                4,
                1,
                1,
                Pipelining::SINGLE,
                CacheLines::AsStored,
                StageLayout::SwizzledBlocks,
            ),
            (
                8,
                4,
                1,
                1,
                Pipelining::DOUBLE,
                CacheLines::AsStored,
                StageLayout::SwizzledBlocks,
            ),
            (
                8,
                4,
                1,
                2,
                Pipelining::SINGLE,
                CacheLines::AsStored,
                StageLayout::SwizzledBlocks,
            ),
            (
                8,
                4,
                1,
                2,
                Pipelining::DOUBLE,
                CacheLines::AsStored,
                StageLayout::SwizzledBlocks,
            ),
        ]
        .map(
            |(keys, heads, planes, planes_along_values, pipelining, values, layout)| Self {
                cube: CubeStagedAttentionMicrokernelSettings {
                    plane: PlaneFragmentAttentionMicrokernelSettings::fragments(
                        held_query_rows,
                        keys,
                    )
                    .querying(QueryHolder::Registers)
                    .along(values),
                    heads: count(heads),
                    planes_along_queries: count(planes),
                    planes_along_values: count(planes_along_values),
                    pipelining,
                    layout,
                    ..cube
                },
            },
        );
        let compact = match CubeStagedAttentionMicrokernelSettings::needs_compact_stages(hw) {
            true => Self::compact_fragment_settings(),
            false => Vec::new(),
        };
        [lead]
            .into_iter()
            .chain(swizzled)
            .chain([split])
            .chain(copied)
            .chain([wide])
            .chain(padded_multi_head)
            .chain(held_query)
            .chain(compact)
            .fold(
                Vec::new(),
                CubeStagedAttentionMicrokernelSettings::push_unique,
            )
    }

    /// Compact `(1, 2)` and `(1, 1)` register-held-query split-value decode settings wrapped for
    /// the hypercube.
    fn compact_decode_settings() -> Vec<Self> {
        CubeStagedAttentionMicrokernelSettings::compact_decode_held_query_settings()
            .into_iter()
            .map(|cube| Self { cube })
            .collect()
    }

    /// Compact `(1, 2)` and `(1, 1)` register-held-query split-value settings for single-query
    /// decode and multi-head prefill on compact shared-memory devices.
    fn compact_fragment_settings() -> Vec<Self> {
        let count = |count: usize| NonZeroUsize::new(count).unwrap();
        let multi_head = [
            (2, 4, 2, 2, Pipelining::SINGLE),
            (1, 4, 2, 2, Pipelining::DOUBLE),
            (2, 4, 2, 4, Pipelining::SINGLE),
            (1, 4, 2, 4, Pipelining::DOUBLE),
        ]
        .map(|(keys, heads, planes, planes_along_values, pipelining)| {
            CubeStagedAttentionMicrokernelSettings {
                plane: PlaneFragmentAttentionMicrokernelSettings::fragments(1, keys)
                    .querying(QueryHolder::Registers)
                    .along(CacheLines::AsStored),
                heads: count(heads),
                planes_along_queries: count(planes),
                planes_along_keys: NonZeroUsize::MIN,
                planes_along_values: count(planes_along_values),
                pipelining,
                layout: StageLayout::SwizzledBlocks,
            }
        });
        CubeStagedAttentionMicrokernelSettings::compact_decode_held_query_settings()
            .into_iter()
            .chain(multi_head)
            .map(|cube| Self { cube })
            .collect()
    }
}

/// Its cube's plane, then what of the cube is not a plane of one head: the heads, the planes along
/// a head's queries and along its keys, the stages in flight and the layout.
impl core::fmt::Display for HypercubeStagedAttentionMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let cube = &self.cube;
        write!(
            f,
            "{}{}{}{}",
            cube.plane,
            cube.plane_layout(),
            cube.pipelining,
            cube.layout
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::features::MmaConfig;
    use cubecl::ir::{ElemType, FloatKind};
    use cubek_std::devices;

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);

    fn cmma_only_hardware() -> Hardware {
        devices::offering_cmma(
            devices::bare_strix_halo(),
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

    fn manual_mma_hardware() -> Hardware {
        devices::offering_mma(
            cmma_only_hardware(),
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

    /// On CMMA-only hardware, `listed` drops swizzled and register-held-query settings while
    /// retaining the lead and both padded-row multi-head settings.
    #[test]
    fn fragment_listed_filters_manual_mma_settings_on_cmma_only_hardware() {
        let hw = cmma_only_hardware();
        let listed = HypercubeStagedAttentionMicrokernelSettings::DEFAULT.listed(&hw);
        let heads: Vec<usize> = listed.iter().map(|s| s.cube.heads.get()).collect();
        assert_eq!(heads, vec![1, 2, 4]);
        assert!(listed.iter().all(|s| {
            s.cube.layout != StageLayout::SwizzledBlocks && s.cube.plane.query == QueryHolder::Stage
        }));
    }

    /// On manual-MMA hardware, `listed` includes both padded-row multi-head candidates and all
    /// four register-held-query eight-head candidates.
    #[test]
    fn fragment_listed_includes_all_six_multi_head_candidates_on_manual_mma_hardware() {
        let hw = manual_mma_hardware();
        let listed = HypercubeStagedAttentionMicrokernelSettings::DEFAULT.listed(&hw);
        let padded_multi_head_count = listed
            .iter()
            .filter(|s| {
                s.cube.layout == StageLayout::PaddedRows
                    && s.cube.plane.query == QueryHolder::Stage
                    && matches!(s.cube.heads.get(), 2 | 4)
            })
            .count();
        let held_query_keys: Vec<usize> = listed
            .iter()
            .filter_map(|s| {
                (s.cube.plane.query == QueryHolder::Registers && s.cube.heads.get() == 8)
                    .then_some(s.cube.plane.seq_kv.get())
            })
            .collect();
        assert_eq!(padded_multi_head_count, 2);
        assert_eq!(held_query_keys, vec![1, 2, 4, 4]);
    }

    /// `DEFAULT.listed` yields exclusively unique settings.
    #[test]
    fn fragment_listed_contains_only_unique_fragment_settings() {
        let hw = manual_mma_hardware();
        let listed = HypercubeStagedAttentionMicrokernelSettings::DEFAULT.listed(&hw);
        for (index, settings) in listed.iter().enumerate() {
            assert!(
                !listed[..index].contains(settings),
                "{settings} is listed twice"
            );
        }
    }

    /// On manual-MMA hardware, `listed` includes single- and double-buffered swizzled `(1, 8)`
    /// register-held-query settings over one and four heads.
    #[test]
    fn fragment_listed_includes_register_held_query_one_by_eight_swizzled_settings() {
        let hw = manual_mma_hardware();
        let listed = HypercubeStagedAttentionMicrokernelSettings::DEFAULT.listed(&hw);
        let one_by_eight: Vec<(usize, usize, Pipelining)> = listed
            .iter()
            .filter(|s| {
                s.cube.plane.query == QueryHolder::Registers
                    && s.cube.plane.seq_q.get() == 1
                    && s.cube.plane.seq_kv.get() == 8
                    && s.cube.planes_along_queries.get() == 1
                    && s.cube.layout == StageLayout::SwizzledBlocks
            })
            .map(|s| {
                (
                    s.cube.heads.get(),
                    s.cube.planes_along_values.get(),
                    s.cube.pipelining,
                )
            })
            .collect();
        assert_eq!(
            one_by_eight,
            vec![
                (1, 1, Pipelining::SINGLE),
                (1, 1, Pipelining::DOUBLE),
                (1, 2, Pipelining::SINGLE),
                (1, 2, Pipelining::DOUBLE),
                (1, 4, Pipelining::SINGLE),
                (1, 4, Pipelining::DOUBLE),
                (4, 1, Pipelining::SINGLE),
                (4, 1, Pipelining::DOUBLE),
                (4, 2, Pipelining::SINGLE),
                (4, 2, Pipelining::DOUBLE),
            ]
        );
    }

    fn large_smem_manual_mma_hardware() -> Hardware {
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

    /// On large shared-memory manual-MMA hardware (`99 KiB`, `16×8×16`), `last_arrival_listed`
    /// lists the lead followed by the exact twenty `(1, 8)` and `(1, 4)` boxes without adding
    /// compact boxes.
    #[test]
    fn last_arrival_listed_includes_one_by_eight_and_one_by_four_decode_settings_on_manual_mma() {
        let hw = large_smem_manual_mma_hardware();
        let listed = HypercubeStagedAttentionMicrokernelSettings::DEFAULT.last_arrival_listed(&hw);
        assert_eq!(listed.len(), 21);
        assert_eq!(
            listed[0],
            HypercubeStagedAttentionMicrokernelSettings::DEFAULT
        );
        let decode_entries: Vec<(usize, usize, usize, Pipelining)> = listed[1..]
            .iter()
            .map(|s| {
                assert!(s.cube.is_decode_held_query());
                (
                    s.cube.plane.seq_kv.get(),
                    s.cube.heads.get(),
                    s.cube.planes_along_values.get(),
                    s.cube.pipelining,
                )
            })
            .collect();
        assert_eq!(
            decode_entries,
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
                (4, 8, 1, Pipelining::SINGLE),
                (4, 8, 1, Pipelining::DOUBLE),
                (4, 1, 1, Pipelining::DOUBLE),
                (4, 1, 2, Pipelining::DOUBLE),
                (4, 1, 4, Pipelining::SINGLE),
                (4, 1, 4, Pipelining::DOUBLE),
            ]
        );
    }

    /// `last_arrival_listed` deduplicates when its lead already appears among the decode entries.
    #[test]
    fn last_arrival_listed_deduplicates_matching_lead() {
        let hw = large_smem_manual_mma_hardware();
        let listed = HypercubeStagedAttentionMicrokernelSettings::DEFAULT.last_arrival_listed(&hw);
        let deduped = listed[11].last_arrival_listed(&hw);
        assert_eq!(deduped.len(), 20);
        assert_eq!(deduped[0], listed[11]);
    }

    /// On compact `64 KiB` manual-MMA hardware (`16×16×16`), `last_arrival_listed` yields
    /// exclusively unique entries.
    #[test]
    fn last_arrival_listed_contains_only_unique_settings_on_compact_shared_memory() {
        let hw = manual_mma_hardware();
        let last_arrival =
            HypercubeStagedAttentionMicrokernelSettings::DEFAULT.last_arrival_listed(&hw);
        for (index, settings) in last_arrival.iter().enumerate() {
            assert!(
                !last_arrival[..index].contains(settings),
                "{settings} is listed twice"
            );
        }
    }

    /// On compact `64 KiB` manual-MMA hardware (`16×16×16`), `last_arrival_listed` appends the
    /// eight compact `(1, 2)` and `(1, 1)` `planes_along_values ∈ {2, 4}` decode boxes.
    #[test]
    fn last_arrival_listed_includes_compact_split_value_boxes_on_64k_lds() {
        let hw = manual_mma_hardware();
        let last_arrival =
            HypercubeStagedAttentionMicrokernelSettings::DEFAULT.last_arrival_listed(&hw);
        assert_eq!(last_arrival.len(), 29);
        let compact: Vec<(usize, usize, usize, Pipelining)> = last_arrival[21..]
            .iter()
            .map(|s| {
                assert!(s.cube.is_decode_held_query());
                (
                    s.cube.plane.seq_kv.get(),
                    s.cube.heads.get(),
                    s.cube.planes_along_values.get(),
                    s.cube.pipelining,
                )
            })
            .collect();
        assert_eq!(
            compact,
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

    /// On compact `64 KiB` manual-MMA hardware (`16×16×16`), `listed` includes compact decode
    /// split-value boxes.
    #[test]
    fn fragment_listed_includes_compact_decode_split_value_boxes_on_64k_lds() {
        let hw = manual_mma_hardware();
        let listed = HypercubeStagedAttentionMicrokernelSettings::DEFAULT.listed(&hw);
        assert!(listed.iter().any(|s| {
            s.cube.plane.query == QueryHolder::Registers
                && s.cube.plane.seq_kv.get() == 2
                && s.cube.planes_along_values.get() == 4
                && s.cube.heads.get() == 1
        }));
    }

    /// On compact `64 KiB` manual-MMA hardware (`16×16×16`), `listed` includes compact multi-head
    /// prefill split-value boxes.
    #[test]
    fn fragment_listed_includes_compact_prefill_split_value_boxes_on_64k_lds() {
        let hw = manual_mma_hardware();
        let listed = HypercubeStagedAttentionMicrokernelSettings::DEFAULT.listed(&hw);
        assert!(listed.iter().any(|s| {
            s.cube.plane.query == QueryHolder::Registers
                && s.cube.plane.seq_kv.get() == 1
                && s.cube.planes_along_values.get() == 4
                && s.cube.heads.get() == 4
                && s.cube.planes_along_queries.get() == 2
        }));
    }

    /// On CMMA-only hardware, `last_arrival_listed` filters out swizzled register-held-query
    /// decode entries and retains only the lead.
    #[test]
    fn last_arrival_listed_retains_only_lead_on_cmma_only_hardware() {
        let hw = cmma_only_hardware();
        let listed = HypercubeStagedAttentionMicrokernelSettings::DEFAULT.last_arrival_listed(&hw);
        assert_eq!(
            listed,
            vec![HypercubeStagedAttentionMicrokernelSettings::DEFAULT]
        );
    }
}
