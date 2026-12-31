use crate::dual_contract::CacheLines;
use crate::dual_contract::cube::CubeStagedDualContractMicrokernelSettings;
use crate::dual_contract::plane::{
    LhsHolder, PlaneFragmentDualContractMicrokernelSettings, ScoreHolder,
};
use core::num::NonZeroUsize;
use cubecl::tile::stage::Pipelining;
use cubek_std::Hardware;
use cubek_std::microkernel::StageLayout;

/// The settings of the staged cube every cube of the hypercube runs: its own walk of its run of the
/// keys is a cube's
/// ([`CubeStagedDualContractMicrokernel`](crate::dual_contract::cube::CubeStagedDualContractMicrokernel)),
/// with every knob a cube has.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HypercubeStagedDualContractMicrokernelSettings {
    pub cube: CubeStagedDualContractMicrokernelSettings,
}

impl HypercubeStagedDualContractMicrokernelSettings {
    /// The lead: the cube's plane fragments' default, a plane of one head a
    /// cube, its planes reading the score through their windows, what every device's fragments
    /// run.
    pub const DEFAULT: Self = Self {
        cube: CubeStagedDualContractMicrokernelSettings {
            plane: PlaneFragmentDualContractMicrokernelSettings {
                score: ScoreHolder::Window,
                ..PlaneFragmentDualContractMicrokernelSettings::fragments(1, 1)
            },
            heads: NonZeroUsize::MIN,
            planes_along_queries: NonZeroUsize::MIN,
            planes_along_keys: NonZeroUsize::MIN,
            planes_along_values: NonZeroUsize::MIN,
            pipelining: Pipelining::SINGLE,
            layout: StageLayout::Strided,
        },
    };

    /// The hypercube's settings worth trying on `hw`, this lead first. Only the stage layouts,
    /// query holders, and value-dim splits its cubes' planes run as named (`laid_as_named`,
    /// `held_as_named`, `splits_values_as_named`).
    ///
    /// # Assumptions
    ///
    /// - `hw` reports the target device's matrix-instruction capabilities accurately.
    ///
    /// # Guarantees
    ///
    /// - Every returned setting appears at most once and satisfies `laid_as_named`,
    ///   `held_as_named`, and `splits_values_as_named` on `hw`.
    pub fn listed(self, hw: &Hardware) -> Vec<Self> {
        Self::fragments_listed(self)
            .into_iter()
            .filter(|settings| {
                settings.cube.laid_as_named(hw)
                    && settings.cube.held_as_named(hw)
                    && settings.cube.splits_values_as_named(hw)
            })
            .collect()
    }

    /// Last-arrival fragment attention settings on `hw`, `self` first: the lead, then swizzled
    /// `(1, 8)` and compact `(1, 4)` register-held-query boxes across one, four, and eight heads
    /// and `planes_along_values ∈ {1, 2, 4}` (single-, double-, and triple-buffered), plus
    /// single-buffered multi-query `(2, 2)` and `(2, 4)` register-held-query swizzled boxes.
    ///
    /// # Assumptions
    ///
    /// - `hw` reports the target device's matrix-instruction capabilities accurately.
    ///
    /// # Guarantees
    ///
    /// - Every returned setting appears at most once and satisfies `laid_as_named`,
    ///   `held_as_named`, and `splits_values_as_named` on `hw`.
    pub fn last_arrival_listed(self, hw: &Hardware) -> Vec<Self> {
        Self::decode_listed(self)
            .into_iter()
            .filter(|settings| {
                settings.cube.laid_as_named(hw)
                    && settings.cube.held_as_named(hw)
                    && settings.cube.splits_values_as_named(hw)
            })
            .collect()
    }
}

impl HypercubeStagedDualContractMicrokernelSettings {
    /// Decode-targeted settings for last-arrival fragment attention: `lead`, then single-,
    /// double-, and triple-buffered swizzled `(1, 8)` and compact `(1, 4)` register-held-query
    /// boxes over one, four, and eight heads.
    fn decode_listed(lead: Self) -> Vec<Self> {
        let count = |count: usize| NonZeroUsize::new(count).unwrap();
        let cube = CubeStagedDualContractMicrokernelSettings::DEFAULT;
        let held_query = [
            (8, 1, 1, Pipelining::SINGLE),
            (8, 1, 1, Pipelining::DOUBLE),
            (8, 1, 2, Pipelining::SINGLE),
            (8, 1, 2, Pipelining::DOUBLE),
            (8, 1, 2, Pipelining::TRIPLE),
            (8, 1, 4, Pipelining::SINGLE),
            (8, 1, 4, Pipelining::DOUBLE),
            (8, 1, 4, Pipelining::TRIPLE),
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
            (4, 1, 2, Pipelining::TRIPLE),
            (4, 1, 4, Pipelining::SINGLE),
            (4, 1, 4, Pipelining::DOUBLE),
            (4, 1, 4, Pipelining::TRIPLE),
        ]
        .map(|(seq_kv, heads, planes_along_values, pipelining)| Self {
            cube: CubeStagedDualContractMicrokernelSettings {
                plane: PlaneFragmentDualContractMicrokernelSettings::fragments(1, seq_kv)
                    .querying(LhsHolder::Registers)
                    .along(CacheLines::AsStored),
                heads: count(heads),
                planes_along_queries: count(1),
                planes_along_values: count(planes_along_values),
                pipelining,
                layout: StageLayout::SwizzledBlocks,
                ..cube
            },
        });
        let multi_query_held = [(2, 2, 4, 1), (2, 2, 2, 2), (2, 4, 4, 1)].map(
            |(seq_q, seq_kv, heads, planes_along_queries)| Self {
                cube: CubeStagedDualContractMicrokernelSettings {
                    plane: PlaneFragmentDualContractMicrokernelSettings::fragments(seq_q, seq_kv)
                        .querying(LhsHolder::Registers)
                        .along(CacheLines::AsStored),
                    heads: count(heads),
                    planes_along_queries: count(planes_along_queries),
                    planes_along_values: count(1),
                    pipelining: Pipelining::SINGLE,
                    layout: StageLayout::SwizzledBlocks,
                    ..cube
                },
            },
        );
        [lead]
            .into_iter()
            .chain(held_query)
            .chain(multi_query_held)
            .fold(
                Vec::new(),
                CubeStagedDualContractMicrokernelSettings::push_unique,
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
    ///   head (`planes_along_values ∈ {1, 2, 4}`) and four heads.
    ///
    /// Every entry holds one plane along its run of keys and is listed at most once.
    fn fragments_listed(lead: Self) -> Vec<Self> {
        let count = |count: usize| NonZeroUsize::new(count).unwrap();
        let cube = CubeStagedDualContractMicrokernelSettings::DEFAULT;
        let swizzled = [(1, 8), (2, 4), (2, 8)].map(|(rows, keys)| Self {
            cube: CubeStagedDualContractMicrokernelSettings {
                plane: PlaneFragmentDualContractMicrokernelSettings::fragments(rows, keys),
                layout: StageLayout::SwizzledBlocks,
                ..cube
            },
        });
        // A prompt of few heads leaves the device short of cubes. Two planes along the queries,
        // the keys split four ways across cubes, take Qwen3-0.6B's and Qwen3-1.7B's prompt of 512
        // on an RTX PRO 6000 to 43 µs, from the cube routine's 49 on the same planes and 74 on one.
        let split = Self {
            cube: CubeStagedDualContractMicrokernelSettings {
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
            cube: CubeStagedDualContractMicrokernelSettings {
                plane: PlaneFragmentDualContractMicrokernelSettings::fragments(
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
            cube: CubeStagedDualContractMicrokernelSettings {
                plane: PlaneFragmentDualContractMicrokernelSettings::fragments(
                    wide_rows, wide_keys,
                ),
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
                cube: CubeStagedDualContractMicrokernelSettings {
                    plane: PlaneFragmentDualContractMicrokernelSettings::fragments(rows, keys),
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
                CacheLines::AlongSteps,
                StageLayout::PaddedRows,
            ),
            (
                2,
                8,
                1,
                1,
                Pipelining::DOUBLE,
                CacheLines::AlongSteps,
                StageLayout::PaddedRows,
            ),
            (
                4,
                8,
                1,
                1,
                Pipelining::SINGLE,
                CacheLines::AlongSteps,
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
                cube: CubeStagedDualContractMicrokernelSettings {
                    plane: PlaneFragmentDualContractMicrokernelSettings::fragments(
                        held_query_rows,
                        keys,
                    )
                    .querying(LhsHolder::Registers)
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
        [lead]
            .into_iter()
            .chain(swizzled)
            .chain([split])
            .chain(copied)
            .chain([wide])
            .chain(padded_multi_head)
            .chain(held_query)
            .fold(
                Vec::new(),
                CubeStagedDualContractMicrokernelSettings::push_unique,
            )
    }
}

/// Its cube's plane, then what of the cube is not a plane of one head: the heads, the planes along
/// a head's queries and along its keys, the stages in flight and the layout.
impl core::fmt::Display for HypercubeStagedDualContractMicrokernelSettings {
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
        let listed = HypercubeStagedDualContractMicrokernelSettings::DEFAULT.listed(&hw);
        let heads: Vec<usize> = listed.iter().map(|s| s.cube.heads.get()).collect();
        assert_eq!(heads, vec![1, 2, 4]);
        assert!(listed.iter().all(|s| {
            s.cube.layout != StageLayout::SwizzledBlocks && s.cube.plane.query == LhsHolder::Stage
        }));
    }

    /// On manual-MMA hardware, `listed` includes both padded-row multi-head candidates and all
    /// four register-held-query eight-head candidates.
    #[test]
    fn fragment_listed_includes_all_six_multi_head_candidates_on_manual_mma_hardware() {
        let hw = manual_mma_hardware();
        let listed = HypercubeStagedDualContractMicrokernelSettings::DEFAULT.listed(&hw);
        let padded_multi_head_count = listed
            .iter()
            .filter(|s| {
                s.cube.layout == StageLayout::PaddedRows
                    && s.cube.plane.query == LhsHolder::Stage
                    && matches!(s.cube.heads.get(), 2 | 4)
            })
            .count();
        let held_query_keys: Vec<usize> = listed
            .iter()
            .filter_map(|s| {
                (s.cube.plane.query == LhsHolder::Registers && s.cube.heads.get() == 8)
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
        let listed = HypercubeStagedDualContractMicrokernelSettings::DEFAULT.listed(&hw);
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
        let listed = HypercubeStagedDualContractMicrokernelSettings::DEFAULT.listed(&hw);
        let one_by_eight: Vec<(usize, usize, Pipelining)> = listed
            .iter()
            .filter(|s| {
                s.cube.plane.query == LhsHolder::Registers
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

    /// On manual-MMA hardware, `last_arrival_listed` lists the lead, all twenty-four decode
    /// `(1, 8)` and `(1, 4)` register-held-query swizzled settings, and the three single-buffered
    /// multi-query `(2, 2)` and `(2, 4)` register-held-query swizzled settings without duplicates,
    /// and deduplicates when `lead` matches one of those entries.
    #[test]
    fn last_arrival_listed_includes_one_by_eight_and_one_by_four_decode_settings_on_manual_mma() {
        let hw = manual_mma_hardware();
        let listed =
            HypercubeStagedDualContractMicrokernelSettings::DEFAULT.last_arrival_listed(&hw);
        assert_eq!(listed.len(), 28);
        assert_eq!(
            listed[0],
            HypercubeStagedDualContractMicrokernelSettings::DEFAULT
        );
        for (index, settings) in listed.iter().enumerate() {
            assert!(
                !listed[..index].contains(settings),
                "{settings} is listed twice"
            );
        }
        let decode_entries: Vec<(usize, usize, usize, Pipelining)> = listed[1..25]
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
                (8, 1, 2, Pipelining::TRIPLE),
                (8, 1, 4, Pipelining::SINGLE),
                (8, 1, 4, Pipelining::DOUBLE),
                (8, 1, 4, Pipelining::TRIPLE),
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
                (4, 1, 2, Pipelining::TRIPLE),
                (4, 1, 4, Pipelining::SINGLE),
                (4, 1, 4, Pipelining::DOUBLE),
                (4, 1, 4, Pipelining::TRIPLE),
            ]
        );
        let multi_query_entries: Vec<(usize, usize, usize, usize, Pipelining)> = listed[25..]
            .iter()
            .map(|s| {
                assert_eq!(s.cube.plane.query, LhsHolder::Registers);
                assert_eq!(s.cube.layout, StageLayout::SwizzledBlocks);
                (
                    s.cube.plane.seq_q.get(),
                    s.cube.plane.seq_kv.get(),
                    s.cube.heads.get(),
                    s.cube.planes_along_queries.get(),
                    s.cube.pipelining,
                )
            })
            .collect();
        assert_eq!(
            multi_query_entries,
            vec![
                (2, 2, 4, 1, Pipelining::SINGLE),
                (2, 2, 2, 2, Pipelining::SINGLE),
                (2, 4, 4, 1, Pipelining::SINGLE),
            ]
        );

        let deduped = listed[13].last_arrival_listed(&hw);
        assert_eq!(deduped.len(), 27);
        assert_eq!(deduped[0], listed[13]);
    }

    /// On CMMA-only hardware, `last_arrival_listed` filters out swizzled register-held-query
    /// decode entries and retains only the lead.
    #[test]
    fn last_arrival_listed_retains_only_lead_on_cmma_only_hardware() {
        let hw = cmma_only_hardware();
        let listed =
            HypercubeStagedDualContractMicrokernelSettings::DEFAULT.last_arrival_listed(&hw);
        assert_eq!(
            listed,
            vec![HypercubeStagedDualContractMicrokernelSettings::DEFAULT]
        );
    }
}
