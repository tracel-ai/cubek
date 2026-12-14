use crate::attention::CacheLines;
use crate::attention::cube::{CubeAttentionMicrokernelSettings, CubeAttentionPlaneSettings};
use crate::attention::plane::{
    PlaneFragmentAttentionMicrokernelSettings, PlaneShuffleAttentionMicrokernelSettings,
    QueryHolder, ScoreHolder,
};
use core::num::NonZeroUsize;
use cubecl::tile::stage::Pipelining;
use cubek_std::Hardware;
use cubek_std::microkernel::StageLayout;

/// The settings of the cube every cube of the hypercube runs: its own walk of its run of the keys
/// is a cube's ([`CubeAttentionMicrokernel`](crate::attention::cube::CubeAttentionMicrokernel)),
/// with every knob a cube has.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HypercubeAttentionMicrokernelSettings {
    pub cube: CubeAttentionMicrokernelSettings,
}

impl HypercubeAttentionMicrokernelSettings {
    /// The lead over plane shuffles: the plane shuffle's default, a plane of one head a cube.
    pub const SHUFFLE: Self = Self {
        cube: CubeAttentionMicrokernelSettings {
            plane: CubeAttentionPlaneSettings::Shuffle(
                PlaneShuffleAttentionMicrokernelSettings::DEFAULT,
            ),
            heads: NonZeroUsize::MIN,
            planes_along_queries: NonZeroUsize::MIN,
            planes_along_keys: NonZeroUsize::MIN,
            pipelining: Pipelining::SINGLE,
            layout: StageLayout::Strided,
        },
    };

    /// The lead over plane fragments: the cube's plane fragments' default, a plane of one head a
    /// cube, its planes reading the score through their windows, what every device's fragments
    /// run.
    pub const FRAGMENT: Self = Self {
        cube: CubeAttentionMicrokernelSettings {
            plane: CubeAttentionPlaneSettings::Fragment(
                PlaneFragmentAttentionMicrokernelSettings {
                    score: ScoreHolder::Window,
                    ..PlaneFragmentAttentionMicrokernelSettings::fragments(1, 1)
                },
            ),
            heads: NonZeroUsize::MIN,
            planes_along_queries: NonZeroUsize::MIN,
            planes_along_keys: NonZeroUsize::MIN,
            pipelining: Pipelining::SINGLE,
            layout: StageLayout::Strided,
        },
    };

    /// The hypercube's settings worth trying on `hw` over planes of the kind this lead runs: its
    /// knobs are worth different values over each plane microkernel, so its list is one for each.
    /// Only the stage layouts and query holders its cubes' planes run as named
    /// ([`CubeAttentionMicrokernelSettings::laid_as_named`],
    /// [`CubeAttentionMicrokernelSettings::held_as_named`]).
    ///
    /// # Assumptions
    ///
    /// - `hw` reports the target device's matrix-instruction capabilities accurately.
    ///
    /// # Guarantees
    ///
    /// - Every returned setting uses the same plane kind as `self`, appears at most once, and
    ///   satisfies [`CubeAttentionMicrokernelSettings::laid_as_named`] and
    ///   [`CubeAttentionMicrokernelSettings::held_as_named`] on `hw`.
    pub fn listed(self, hw: &Hardware) -> Vec<Self> {
        let listed = match self.cube.plane {
            CubeAttentionPlaneSettings::Fragment(_) => Self::fragments_listed(self),
            CubeAttentionPlaneSettings::Shuffle(_) => Self::shuffles_listed(self),
        };
        listed
            .into_iter()
            .filter(|settings| settings.cube.laid_as_named(hw) && settings.cube.held_as_named(hw))
            .collect()
    }
}

impl HypercubeAttentionMicrokernelSettings {
    /// Every one of two, four and eight rows a plane, eight and sixteen units on a key and two and
    /// four keys in flight, a plane a cube; then four planes along a cube's run of the keys over
    /// the same units and keys at two rows, four and eight planes at four rows, and four planes at
    /// eight rows.
    ///
    /// A decode step's rows are its head group: two, four or eight query heads to a key head. A
    /// plane of four rows on a group of two spends half its arithmetic on rows that hold no query.
    ///
    /// Planes along the keys put more reads in flight on a cube without adding slots to merge: a
    /// cube's planes merge into its one slot before it is stored.
    fn shuffles_listed(lead: Self) -> Vec<Self> {
        let count = |count: usize| NonZeroUsize::new(count).unwrap();
        let plane =
            |rows, units_per_key, keys_in_flight| PlaneShuffleAttentionMicrokernelSettings {
                seq_q: count(rows),
                units_per_key: count(units_per_key),
                keys_in_flight: count(keys_in_flight),
            };
        let mut layouts = Vec::new();
        for (rows, planes_along_keys) in [(2, 1), (4, 1), (8, 1), (2, 4), (4, 4), (4, 8)] {
            for units_per_key in [8, 16] {
                for keys_in_flight in [2, 4] {
                    layouts.push((
                        plane(rows, units_per_key, keys_in_flight),
                        planes_along_keys,
                    ));
                }
            }
        }
        let (wide_rows, wide_units_per_key, wide_keys_in_flight, wide_planes_along_keys) =
            (8, 16, 2, 4);
        layouts.push((
            plane(wide_rows, wide_units_per_key, wide_keys_in_flight),
            wide_planes_along_keys,
        ));
        layouts
            .into_iter()
            .map(|(plane, planes_along_keys)| Self {
                cube: CubeAttentionMicrokernelSettings {
                    plane: CubeAttentionPlaneSettings::Shuffle(plane),
                    planes_along_keys: count(planes_along_keys),
                    ..lead.cube
                },
            })
            .collect()
    }

    /// Its default, then:
    /// - swizzled fragment boxes `(1, 8)`, `(2, 4)`, and `(2, 8)` over one plane along queries;
    /// - the `(1, 8)` swizzled box split across two planes along queries;
    /// - double-buffered swizzled `(1, 4)` boxes over `2×4` and `4×2` heads by query planes;
    /// - a double-buffered swizzled `(1, 8)` box over four heads and two query planes;
    /// - single-buffered padded-row `(1, 1)` multi-head boxes over two and four heads;
    /// - register-held-query eight-head boxes over one, two, and four key fragments in padded rows
    ///   and swizzled blocks.
    ///
    /// Every entry holds one plane along its run of keys and is listed at most once.
    fn fragments_listed(lead: Self) -> Vec<Self> {
        let count = |count: usize| NonZeroUsize::new(count).unwrap();
        let cube = CubeAttentionMicrokernelSettings::FRAGMENT;
        let swizzled = [(1, 8), (2, 4), (2, 8)].map(|(rows, keys)| Self {
            cube: CubeAttentionMicrokernelSettings {
                plane: CubeAttentionPlaneSettings::Fragment(
                    PlaneFragmentAttentionMicrokernelSettings::fragments(rows, keys),
                ),
                layout: StageLayout::SwizzledBlocks,
                ..cube
            },
        });
        // A prompt of few heads leaves the device short of cubes. Two planes along the queries,
        // the keys split four ways across cubes, take Qwen3-0.6B's and Qwen3-1.7B's prompt of 512
        // on an RTX PRO 6000 to 43 µs, from the cube routine's 49 on the same planes and 74 on one.
        let split = Self {
            cube: CubeAttentionMicrokernelSettings {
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
            cube: CubeAttentionMicrokernelSettings {
                plane: CubeAttentionPlaneSettings::Fragment(
                    PlaneFragmentAttentionMicrokernelSettings::fragments(copied_rows, copied_keys),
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
            cube: CubeAttentionMicrokernelSettings {
                plane: CubeAttentionPlaneSettings::Fragment(
                    PlaneFragmentAttentionMicrokernelSettings::fragments(wide_rows, wide_keys),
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
                cube: CubeAttentionMicrokernelSettings {
                    plane: CubeAttentionPlaneSettings::Fragment(
                        PlaneFragmentAttentionMicrokernelSettings::fragments(rows, keys),
                    ),
                    heads: count(heads),
                    planes_along_queries: count(planes),
                    layout: StageLayout::PaddedRows,
                    ..cube
                },
            });
        // Multi-head boxes holding their query in registers: zero query shared memory so every
        // head of a GQA group shares one staged KV read within 64 KiB shared memory even at a
        // head dim of 256.
        let held_query_rows = 1;
        let held_query = [
            (
                1,
                8,
                1,
                Pipelining::DOUBLE,
                CacheLines::AlongKeys,
                StageLayout::PaddedRows,
            ),
            (
                2,
                8,
                1,
                Pipelining::DOUBLE,
                CacheLines::AlongKeys,
                StageLayout::PaddedRows,
            ),
            (
                4,
                8,
                1,
                Pipelining::SINGLE,
                CacheLines::AlongKeys,
                StageLayout::PaddedRows,
            ),
            (
                4,
                8,
                1,
                Pipelining::DOUBLE,
                CacheLines::AsStored,
                StageLayout::SwizzledBlocks,
            ),
        ]
        .map(|(keys, heads, planes, pipelining, values, layout)| Self {
            cube: CubeAttentionMicrokernelSettings {
                plane: CubeAttentionPlaneSettings::Fragment(
                    PlaneFragmentAttentionMicrokernelSettings::fragments(held_query_rows, keys)
                        .querying(QueryHolder::Registers)
                        .along(values),
                ),
                heads: count(heads),
                planes_along_queries: count(planes),
                pipelining,
                layout,
                ..cube
            },
        });
        [lead]
            .into_iter()
            .chain(swizzled)
            .chain([split])
            .chain(copied)
            .chain([wide])
            .chain(padded_multi_head)
            .chain(held_query)
            .fold(Vec::new(), CubeAttentionMicrokernelSettings::push_unique)
    }
}

/// Its cube's plane, then what of the cube is not a plane of one head: the heads, the planes along
/// a head's queries and along its keys, the stages in flight and the layout.
impl core::fmt::Display for HypercubeAttentionMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let cube = &self.cube;
        write!(f, "{}", cube.plane)?;
        for (name, count) in [
            ("heads", cube.heads),
            ("planes_along_queries", cube.planes_along_queries),
            ("planes_along_keys", cube.planes_along_keys),
        ]
        .into_iter()
        .filter(|&(_, count)| count.get() > 1)
        {
            write!(f, " {name}={count}")?;
        }
        write!(f, "{}{}", cube.pipelining, cube.layout)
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
            devices::strix_halo(),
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
        let listed = HypercubeAttentionMicrokernelSettings::FRAGMENT.listed(&hw);
        let heads: Vec<usize> = listed.iter().map(|s| s.cube.heads.get()).collect();
        assert_eq!(heads, vec![1, 2, 4]);
        assert!(listed.iter().all(|s| {
            s.cube.layout != StageLayout::SwizzledBlocks && !s.cube.plane.holds_query()
        }));
    }

    /// On manual-MMA hardware, `listed` includes both padded-row multi-head candidates and all
    /// four register-held-query eight-head candidates.
    #[test]
    fn fragment_listed_includes_all_six_multi_head_candidates_on_manual_mma_hardware() {
        let hw = manual_mma_hardware();
        let listed = HypercubeAttentionMicrokernelSettings::FRAGMENT.listed(&hw);
        let padded_multi_head_count = listed
            .iter()
            .filter(|s| {
                s.cube.layout == StageLayout::PaddedRows
                    && !s.cube.plane.holds_query()
                    && matches!(s.cube.heads.get(), 2 | 4)
            })
            .count();
        let held_query_keys: Vec<usize> = listed
            .iter()
            .filter_map(|s| match s.cube.plane {
                CubeAttentionPlaneSettings::Fragment(plane)
                    if plane.query == QueryHolder::Registers && s.cube.heads.get() == 8 =>
                {
                    Some(plane.seq_kv.get())
                }
                _ => None,
            })
            .collect();
        assert_eq!(padded_multi_head_count, 2);
        assert_eq!(held_query_keys, vec![1, 2, 4, 4]);
    }

    /// `FRAGMENT.listed` yields exclusively fragment settings with no duplicate entries.
    #[test]
    fn fragment_listed_contains_only_unique_fragment_settings() {
        let hw = manual_mma_hardware();
        let listed = HypercubeAttentionMicrokernelSettings::FRAGMENT.listed(&hw);
        assert!(
            listed
                .iter()
                .all(|s| matches!(s.cube.plane, CubeAttentionPlaneSettings::Fragment(_)))
        );
        for (index, settings) in listed.iter().enumerate() {
            assert!(
                !listed[..index].contains(settings),
                "{settings} is listed twice"
            );
        }
    }

    /// `SHUFFLE.listed` yields exclusively shuffle settings with no duplicate entries.
    #[test]
    fn shuffle_listed_contains_only_unique_shuffle_settings() {
        let hw = manual_mma_hardware();
        let listed = HypercubeAttentionMicrokernelSettings::SHUFFLE.listed(&hw);
        assert!(
            listed
                .iter()
                .all(|s| matches!(s.cube.plane, CubeAttentionPlaneSettings::Shuffle(_)))
        );
        for (index, settings) in listed.iter().enumerate() {
            assert!(
                !listed[..index].contains(settings),
                "{settings} is listed twice"
            );
        }
    }
}
