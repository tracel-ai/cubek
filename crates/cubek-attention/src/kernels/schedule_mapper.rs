//! Internal behavior struct ([`AttentionScheduleMapper`]) mapping attention settings, workspaces,
//! and kernel candidate grids onto `cubek-compose` scope settings.

use crate::kernels::{
    AttentionKernel, AttentionRoutineSettings, AttentionWorkspaceBytes,
    CubeShuffleAttentionRoutineSettings, CubeStagedAttentionRoutineSettings,
    HypercubeFragmentPartialAttentionRoutineSettings,
    HypercubeLastArrivalFragmentAttentionRoutineSettings, HypercubeShuffleAttentionRoutineSettings,
    HypercubeStreamFragmentAttentionRoutineSettings, QueryOrder, UnitAttentionRoutineSettings,
};
use core::num::NonZeroUsize;
use cubek_compose::settings::{
    CubeCompositionSettings, CubeDualContractSettings, CubeStagedDualContractMicrokernelSettings,
    CubeUnstagedDualContractMicrokernelSettings, DualContractRowOrder,
    HypercubeCompositionSettings, HypercubeDualContractSettings,
    HypercubeStagedDualContractMicrokernelSettings,
    HypercubeUnstagedDualContractMicrokernelSettings, OnlineSoftmaxMergeSettings,
    PlaneCompositionSettings, PlaneShuffleDualContractMicrokernelSettings, PlaneStageSettings,
    ScopeSettings, UnitCompositionSettings, UnitDualContractSettings,
};
use cubek_compose::{WorkspaceBudget, WorkspacePolicy};
use cubek_std::Hardware;

const DEFAULT_HELPER_UNITS_PER_CUBE: u32 = 256;
const COMPACT_UNIT_REGISTER_COUNT: usize = 128;

/// Crate-private behavior struct mapping attention settings and workspace capacities to
/// `cubek-compose` [`ScopeSettings`] and [`WorkspacePolicy`].
pub(crate) struct AttentionScheduleMapper;

impl AttentionScheduleMapper {
    /// Maps one [`AttentionRoutineSettings`] variant to its corresponding [`ScopeSettings`].
    pub(crate) fn map_settings(settings: AttentionRoutineSettings) -> ScopeSettings {
        match settings {
            AttentionRoutineSettings::Unit(s) => ScopeSettings::Unit(UnitCompositionSettings {
                dual_contract: Some(UnitDualContractSettings {
                    microkernel: s.microkernel,
                    plane_count: s.planes,
                }),
                ..UnitCompositionSettings::DEFAULT
            }),
            AttentionRoutineSettings::CubeStaged(s) => {
                ScopeSettings::Cube(CubeCompositionSettings {
                    dual_contract: Some(CubeDualContractSettings::Staged {
                        microkernel: s.microkernel,
                        row_order: Self::map_row_order(s.queries),
                    }),
                    ..CubeCompositionSettings::DEFAULT
                })
            }
            AttentionRoutineSettings::CubeShuffle(s) => {
                ScopeSettings::Cube(CubeCompositionSettings {
                    dual_contract: Some(CubeDualContractSettings::Unstaged {
                        microkernel: s.microkernel,
                        row_order: Self::map_row_order(s.queries),
                    }),
                    ..CubeCompositionSettings::DEFAULT
                })
            }
            AttentionRoutineSettings::HypercubeLastArrivalShuffle(s) => {
                ScopeSettings::Hypercube(HypercubeCompositionSettings {
                    dual_contract: Some(HypercubeDualContractSettings::LastArrivalUnstaged {
                        microkernel: s.microkernel,
                        cubes_along_steps_count: s.cubes_along_keys,
                    }),
                    ..HypercubeCompositionSettings::DEFAULT
                })
            }
            AttentionRoutineSettings::HypercubeShufflePartial(s) => {
                ScopeSettings::Hypercube(HypercubeCompositionSettings {
                    dual_contract: Some(HypercubeDualContractSettings::PartialUnstaged {
                        microkernel: s.microkernel,
                        cubes_along_steps_count: s.cubes_along_keys,
                    }),
                    ..HypercubeCompositionSettings::DEFAULT
                })
            }
            AttentionRoutineSettings::HypercubeLastArrivalFragment(s) => {
                ScopeSettings::Hypercube(HypercubeCompositionSettings {
                    dual_contract: Some(HypercubeDualContractSettings::LastArrivalStaged {
                        microkernel: s.microkernel,
                        cubes_along_steps_count: s.cubes_along_keys,
                    }),
                    ..HypercubeCompositionSettings::DEFAULT
                })
            }
            AttentionRoutineSettings::HypercubeFragmentPartial(s) => {
                ScopeSettings::Hypercube(HypercubeCompositionSettings {
                    dual_contract: Some(HypercubeDualContractSettings::PartialStaged {
                        microkernel: s.microkernel,
                        cubes_along_steps_count: s.cubes_along_keys,
                    }),
                    ..HypercubeCompositionSettings::DEFAULT
                })
            }
            AttentionRoutineSettings::HypercubeStreamFragment(s) => {
                ScopeSettings::Hypercube(HypercubeCompositionSettings {
                    dual_contract: Some(HypercubeDualContractSettings::StreamStaged {
                        microkernel: s.microkernel,
                        cubes_per_worker_count: s.cubes_per_worker,
                    }),
                    ..HypercubeCompositionSettings::DEFAULT
                })
            }
        }
    }

    /// Maps an attention [`QueryOrder`] to [`DualContractRowOrder`].
    pub(crate) const fn map_row_order(order: QueryOrder) -> DualContractRowOrder {
        match order {
            QueryOrder::InOrder => DualContractRowOrder::InOrder,
            QueryOrder::LastFirst => DualContractRowOrder::LastFirst,
        }
    }

    /// Translates an optional [`AttentionWorkspaceBytes`] capacity into `cubek-compose`'s
    /// [`WorkspacePolicy`].
    pub(crate) fn map_workspace_policy(
        workspace: Option<AttentionWorkspaceBytes>,
    ) -> WorkspacePolicy {
        let Some(cap) = workspace else {
            return WorkspacePolicy::Absent;
        };
        if cap == AttentionWorkspaceBytes::UNBOUNDED {
            return WorkspacePolicy::Unbounded;
        }
        let elem_bytes = size_of::<f32>() as u64;
        let counter_bytes = size_of::<u32>() as u64;
        WorkspacePolicy::Bounded(WorkspaceBudget {
            value_count: (cap.partials_bytes / elem_bytes).min(usize::MAX as u64) as usize,
            index_count: 0,
            arrival_count: (cap.arrivals_bytes / counter_bytes).min(usize::MAX as u64) as usize,
            partials_start_bytes: 0,
            partial_indices_start_bytes: 0,
            arrivals_start_bytes: 0,
        })
    }

    /// Maps a unit-scope query-cast helper launch to its [`ScopeSettings`].
    pub(crate) const fn map_query_cast_settings() -> ScopeSettings {
        ScopeSettings::Unit(UnitCompositionSettings {
            units_per_cube_count: DEFAULT_HELPER_UNITS_PER_CUBE,
            ..UnitCompositionSettings::DEFAULT
        })
    }

    /// Maps a unit-scope page-index composition helper launch to its [`ScopeSettings`].
    pub(crate) const fn map_page_compose_settings() -> ScopeSettings {
        ScopeSettings::Unit(UnitCompositionSettings {
            units_per_cube_count: DEFAULT_HELPER_UNITS_PER_CUBE,
            ..UnitCompositionSettings::DEFAULT
        })
    }

    /// Maps a plane-scope split-keys online-softmax merge launch to its [`ScopeSettings`].
    pub(crate) const fn map_split_merge_settings(slot_width_scalars: usize) -> ScopeSettings {
        ScopeSettings::Plane(PlaneCompositionSettings {
            planes_per_cube_count: 1,
            stage: Some(PlaneStageSettings::OnlineSoftmaxMerge(
                OnlineSoftmaxMergeSettings {
                    slot_width_count: NonZeroUsize::new(slot_width_scalars),
                },
            )),
            ..PlaneCompositionSettings::DEFAULT
        })
    }

    /// Lists all candidate settings for `kernel` on `hw`, lead first.
    pub(crate) fn map_kernel_settings(
        hw: &Hardware,
        kernel: AttentionKernel,
    ) -> Vec<AttentionRoutineSettings> {
        match kernel {
            AttentionKernel::Unit => list_unit_settings(hw)
                .into_iter()
                .map(AttentionRoutineSettings::Unit)
                .collect(),
            AttentionKernel::CubeStaged => list_cube_staged_settings(hw)
                .into_iter()
                .map(AttentionRoutineSettings::CubeStaged)
                .collect(),
            AttentionKernel::CubeShuffle => list_cube_shuffle_settings()
                .into_iter()
                .map(AttentionRoutineSettings::CubeShuffle)
                .collect(),
            AttentionKernel::HypercubeLastArrivalShuffle => {
                list_hypercube_shuffle_settings(hw, true)
                    .into_iter()
                    .map(AttentionRoutineSettings::HypercubeLastArrivalShuffle)
                    .collect()
            }
            AttentionKernel::HypercubeShufflePartial => list_hypercube_shuffle_settings(hw, false)
                .into_iter()
                .map(AttentionRoutineSettings::HypercubeShufflePartial)
                .collect(),
            AttentionKernel::HypercubeLastArrivalFragment => {
                list_hypercube_last_arrival_fragment_settings(hw)
                    .into_iter()
                    .map(AttentionRoutineSettings::HypercubeLastArrivalFragment)
                    .collect()
            }
            AttentionKernel::HypercubeFragmentPartial => {
                list_hypercube_fragment_partial_settings(hw)
                    .into_iter()
                    .map(AttentionRoutineSettings::HypercubeFragmentPartial)
                    .collect()
            }
            AttentionKernel::HypercubeStreamFragment => list_hypercube_stream_fragment_settings(hw)
                .into_iter()
                .map(AttentionRoutineSettings::HypercubeStreamFragment)
                .collect(),
        }
    }
}

fn list_unit_settings(hw: &Hardware) -> Vec<UnitAttentionRoutineSettings> {
    let lead = UnitAttentionRoutineSettings::DEFAULT;
    let full = UnitAttentionRoutineSettings {
        planes: NonZeroUsize::new(hw.full_cube_planes().max(1)).expect("non-zero"),
        ..lead
    };
    UnitDualContractSettings::listed_microkernels(hw)
        .into_iter()
        .map(|microkernel| UnitAttentionRoutineSettings {
            microkernel,
            ..lead
        })
        .chain([full])
        .collect()
}

fn list_cube_staged_settings(hw: &Hardware) -> Vec<CubeStagedAttentionRoutineSettings> {
    let last_first = CubeStagedDualContractMicrokernelSettings::DEFAULT
        .listed(hw)
        .into_iter()
        .map(|microkernel| CubeStagedAttentionRoutineSettings {
            microkernel,
            queries: QueryOrder::LastFirst,
        });
    core::iter::once(CubeStagedAttentionRoutineSettings::DEFAULT)
        .chain(last_first)
        .collect()
}

fn list_cube_shuffle_settings() -> Vec<CubeShuffleAttentionRoutineSettings> {
    CubeUnstagedDualContractMicrokernelSettings::DEFAULT
        .listed()
        .into_iter()
        .map(|microkernel| CubeShuffleAttentionRoutineSettings {
            microkernel,
            queries: QueryOrder::InOrder,
        })
        .chain([CubeShuffleAttentionRoutineSettings {
            queries: QueryOrder::LastFirst,
            ..CubeShuffleAttentionRoutineSettings::DEFAULT
        }])
        .collect()
}

fn list_hypercube_shuffle_settings(
    hw: &Hardware,
    last_arrival: bool,
) -> Vec<HypercubeShuffleAttentionRoutineSettings> {
    if last_arrival && HypercubeDualContractSettings::admits_last_arrival(hw).is_err() {
        return Vec::new();
    }
    let count = |n: usize| NonZeroUsize::new(n).expect("non-zero");
    let lead = HypercubeShuffleAttentionRoutineSettings::DEFAULT;
    let mut settings: Vec<HypercubeShuffleAttentionRoutineSettings> = [8, 16, 32]
        .into_iter()
        .flat_map(|cubes| {
            HypercubeUnstagedDualContractMicrokernelSettings::DEFAULT
                .listed()
                .into_iter()
                .map(
                    move |microkernel| HypercubeShuffleAttentionRoutineSettings {
                        microkernel,
                        cubes_along_keys: count(cubes),
                    },
                )
        })
        .collect();
    settings.sort_by_key(|s| *s != lead);
    let with_plane = |plane| HypercubeShuffleAttentionRoutineSettings {
        microkernel: HypercubeUnstagedDualContractMicrokernelSettings {
            cube: CubeUnstagedDualContractMicrokernelSettings {
                plane,
                ..lead.microkernel.cube
            },
        },
        ..lead
    };
    let lead_plane = PlaneShuffleDualContractMicrokernelSettings::DEFAULT;
    settings.extend(
        [2, 4].map(|cubes| HypercubeShuffleAttentionRoutineSettings {
            cubes_along_keys: count(cubes),
            ..lead
        }),
    );
    settings.extend([1, 8].map(|keys_in_flight| {
        with_plane(PlaneShuffleDualContractMicrokernelSettings {
            keys_in_flight: count(keys_in_flight),
            ..lead_plane
        })
    }));
    for (units_per_key, keys_in_flight) in [(4, 1), (4, 2), (4, 4), (4, 8), (8, 1), (8, 8)] {
        settings.push(with_plane(PlaneShuffleDualContractMicrokernelSettings {
            units_per_key: count(units_per_key),
            keys_in_flight: count(keys_in_flight),
            ..lead_plane
        }));
    }
    if hw
        .properties
        .hardware
        .unit_register_count()
        .is_some_and(|regs| regs <= COMPACT_UNIT_REGISTER_COUNT)
    {
        append_compact_register_shuffle_settings(&mut settings, lead, lead_plane);
    } else {
        settings.push(with_plane(PlaneShuffleDualContractMicrokernelSettings {
            units_per_key: count(32),
            ..lead_plane
        }));
    }
    settings
}

fn append_compact_register_shuffle_settings(
    settings: &mut Vec<HypercubeShuffleAttentionRoutineSettings>,
    lead: HypercubeShuffleAttentionRoutineSettings,
    lead_plane: PlaneShuffleDualContractMicrokernelSettings,
) {
    let count = |n: usize| NonZeroUsize::new(n).expect("non-zero");
    for cubes in [4, 8, 16, 32] {
        for planes in [1, 2, 4] {
            for keys_in_flight in [1, 2, 4] {
                if planes == 4 && keys_in_flight == 1 {
                    continue;
                }
                settings.push(HypercubeShuffleAttentionRoutineSettings {
                    microkernel: HypercubeUnstagedDualContractMicrokernelSettings {
                        cube: CubeUnstagedDualContractMicrokernelSettings {
                            plane: PlaneShuffleDualContractMicrokernelSettings {
                                units_per_key: count(32),
                                keys_in_flight: count(keys_in_flight),
                                ..lead_plane
                            },
                            planes_along_keys: count(planes),
                            ..lead.microkernel.cube
                        },
                    },
                    cubes_along_keys: count(cubes),
                });
            }
        }
    }
    for seq_q in [2, 4, 8] {
        for cubes in [4, 8] {
            for planes in [1, 2] {
                settings.push(HypercubeShuffleAttentionRoutineSettings {
                    microkernel: HypercubeUnstagedDualContractMicrokernelSettings {
                        cube: CubeUnstagedDualContractMicrokernelSettings {
                            plane: PlaneShuffleDualContractMicrokernelSettings {
                                seq_q: count(seq_q),
                                units_per_key: count(32),
                                keys_in_flight: count(2),
                            },
                            planes_along_keys: count(planes),
                            ..lead.microkernel.cube
                        },
                    },
                    cubes_along_keys: count(cubes),
                });
            }
        }
    }
}

fn list_hypercube_last_arrival_fragment_settings(
    hw: &Hardware,
) -> Vec<HypercubeLastArrivalFragmentAttentionRoutineSettings> {
    if HypercubeDualContractSettings::admits_last_arrival(hw).is_err() {
        return Vec::new();
    }
    [8, 4, 2, 3, 6, 7, 10, 12, 16, 24, 32]
        .into_iter()
        .flat_map(|cubes| {
            HypercubeStagedDualContractMicrokernelSettings::DEFAULT
                .last_arrival_listed(hw)
                .into_iter()
                .map(
                    move |microkernel| HypercubeLastArrivalFragmentAttentionRoutineSettings {
                        microkernel,
                        cubes_along_keys: NonZeroUsize::new(cubes).expect("non-zero"),
                    },
                )
        })
        .collect()
}

fn list_hypercube_fragment_partial_settings(
    hw: &Hardware,
) -> Vec<HypercubeFragmentPartialAttentionRoutineSettings> {
    [8, 4, 2, 3, 6, 16, 32, 64, 7, 10, 13]
        .into_iter()
        .flat_map(|cubes| {
            HypercubeStagedDualContractMicrokernelSettings::DEFAULT
                .listed(hw)
                .into_iter()
                .map(
                    move |microkernel| HypercubeFragmentPartialAttentionRoutineSettings {
                        microkernel,
                        cubes_along_keys: NonZeroUsize::new(cubes).expect("non-zero"),
                    },
                )
        })
        .collect()
}

fn list_hypercube_stream_fragment_settings(
    hw: &Hardware,
) -> Vec<HypercubeStreamFragmentAttentionRoutineSettings> {
    if HypercubeDualContractSettings::admits_last_arrival(hw).is_err() || hw.workers().is_none() {
        return Vec::new();
    }
    [1, 2]
        .into_iter()
        .flat_map(|cubes| {
            HypercubeStagedDualContractMicrokernelSettings::DEFAULT
                .listed(hw)
                .into_iter()
                .map(
                    move |microkernel| HypercubeStreamFragmentAttentionRoutineSettings {
                        microkernel,
                        cubes_per_worker: NonZeroUsize::new(cubes).expect("non-zero"),
                    },
                )
        })
        .collect()
}
