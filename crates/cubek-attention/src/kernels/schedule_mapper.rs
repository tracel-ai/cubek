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

const COMPACT_DEFAULT_Q_GRID: &[(usize, usize, usize)] = &[
    (4, 1, 1),
    (4, 1, 2),
    (4, 1, 4),
    (4, 2, 1),
    (4, 2, 2),
    (4, 2, 4),
    (4, 4, 2),
    (4, 4, 4),
    (8, 1, 1),
    (8, 1, 2),
    (8, 1, 4),
    (8, 2, 1),
    (8, 2, 2),
    (8, 2, 4),
    (8, 4, 2),
    (8, 4, 4),
    (16, 1, 1),
    (16, 1, 2),
    (16, 1, 4),
    (16, 2, 1),
    (16, 2, 2),
    (16, 2, 4),
    (16, 4, 2),
    (16, 4, 4),
    (32, 1, 1),
    (32, 1, 2),
    (32, 1, 4),
    (32, 2, 1),
    (32, 2, 2),
    (32, 2, 4),
    (32, 4, 2),
    (32, 4, 4),
];
const COMPACT_MULTI_Q_GRID: &[(usize, usize, usize)] = &[
    (2, 4, 1),
    (2, 4, 2),
    (2, 8, 1),
    (2, 8, 2),
    (4, 4, 1),
    (4, 4, 2),
    (4, 8, 1),
    (4, 8, 2),
    (8, 4, 1),
    (8, 4, 2),
    (8, 8, 1),
    (8, 8, 2),
];

const fn nonzero_count(count: usize) -> NonZeroUsize {
    NonZeroUsize::MIN.saturating_add(count.saturating_sub(1))
}

/// Crate-private behavior struct mapping attention settings and workspace capacities to
/// `cubek-compose` [`ScopeSettings`] and [`WorkspacePolicy`].
pub struct AttentionScheduleMapper;

impl AttentionScheduleMapper {
    /// Maps one [`AttentionRoutineSettings`] variant to its corresponding [`ScopeSettings`].
    pub fn map_settings(settings: AttentionRoutineSettings) -> ScopeSettings {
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
    pub const fn map_row_order(order: QueryOrder) -> DualContractRowOrder {
        match order {
            QueryOrder::InOrder => DualContractRowOrder::InOrder,
            QueryOrder::LastFirst => DualContractRowOrder::LastFirst,
        }
    }

    /// Translates an optional [`AttentionWorkspaceBytes`] capacity into `cubek-compose`'s
    /// [`WorkspacePolicy`].
    pub fn map_workspace_policy(workspace: Option<AttentionWorkspaceBytes>) -> WorkspacePolicy {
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
    pub const fn map_query_cast_settings() -> ScopeSettings {
        ScopeSettings::Unit(UnitCompositionSettings {
            units_per_cube_count: DEFAULT_HELPER_UNITS_PER_CUBE,
            ..UnitCompositionSettings::DEFAULT
        })
    }

    /// Maps a unit-scope page-index composition helper launch to its [`ScopeSettings`].
    pub const fn map_page_compose_settings() -> ScopeSettings {
        ScopeSettings::Unit(UnitCompositionSettings {
            units_per_cube_count: DEFAULT_HELPER_UNITS_PER_CUBE,
            ..UnitCompositionSettings::DEFAULT
        })
    }

    /// Maps a plane-scope split-keys online-softmax merge launch to its [`ScopeSettings`].
    pub const fn map_split_merge_settings(slot_width_scalars: usize) -> ScopeSettings {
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
    pub fn map_kernel_settings(
        hw: &Hardware,
        kernel: AttentionKernel,
    ) -> Vec<AttentionRoutineSettings> {
        match kernel {
            AttentionKernel::Unit => {
                let lead = UnitAttentionRoutineSettings::DEFAULT;
                let full = UnitAttentionRoutineSettings {
                    planes: nonzero_count(hw.full_cube_planes()),
                    ..lead
                };
                UnitDualContractSettings::listed_microkernels(hw)
                    .into_iter()
                    .map(|microkernel| UnitAttentionRoutineSettings {
                        microkernel,
                        ..lead
                    })
                    .chain([full])
                    .map(AttentionRoutineSettings::Unit)
                    .collect()
            }
            AttentionKernel::CubeStaged => {
                let last_first = CubeStagedDualContractMicrokernelSettings::DEFAULT
                    .listed(hw)
                    .into_iter()
                    .map(|microkernel| CubeStagedAttentionRoutineSettings {
                        microkernel,
                        queries: QueryOrder::LastFirst,
                    });
                core::iter::once(CubeStagedAttentionRoutineSettings::DEFAULT)
                    .chain(last_first)
                    .map(AttentionRoutineSettings::CubeStaged)
                    .collect()
            }
            AttentionKernel::CubeShuffle => CubeUnstagedDualContractMicrokernelSettings::DEFAULT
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
                .map(AttentionRoutineSettings::CubeShuffle)
                .collect(),
            AttentionKernel::HypercubeLastArrivalShuffle => list_hypercube_shuffle_settings(
                hw,
                true,
                AttentionRoutineSettings::HypercubeLastArrivalShuffle,
            ),
            AttentionKernel::HypercubeShufflePartial => list_hypercube_shuffle_settings(
                hw,
                false,
                AttentionRoutineSettings::HypercubeShufflePartial,
            ),
            AttentionKernel::HypercubeLastArrivalFragment => {
                if !HypercubeDualContractSettings::supports_last_arrival(hw) {
                    return Vec::new();
                }
                let microkernels =
                    HypercubeStagedDualContractMicrokernelSettings::DEFAULT.last_arrival_listed(hw);
                let cubes =
                    with_worker_divisors(hw, &[8, 4, 2, 3, 6, 7, 10, 12, 16, 24, 32], 12, 32);
                map_per_cube(&cubes, &microkernels, |microkernel, cubes_along_keys| {
                    AttentionRoutineSettings::HypercubeLastArrivalFragment(
                        HypercubeLastArrivalFragmentAttentionRoutineSettings {
                            microkernel,
                            cubes_along_keys,
                        },
                    )
                })
            }
            AttentionKernel::HypercubeFragmentPartial => {
                let microkernels =
                    HypercubeStagedDualContractMicrokernelSettings::DEFAULT.listed(hw);
                map_per_cube(
                    &[8, 4, 2, 3, 6, 16, 32, 64, 7, 10, 13],
                    &microkernels,
                    |microkernel, cubes_along_keys| {
                        AttentionRoutineSettings::HypercubeFragmentPartial(
                            HypercubeFragmentPartialAttentionRoutineSettings {
                                microkernel,
                                cubes_along_keys,
                            },
                        )
                    },
                )
            }
            AttentionKernel::HypercubeStreamFragment => {
                if !HypercubeDualContractSettings::supports_last_arrival(hw)
                    || hw.workers().is_none()
                {
                    return Vec::new();
                }
                let microkernels =
                    HypercubeStagedDualContractMicrokernelSettings::DEFAULT.listed(hw);
                map_per_cube(&[1, 2], &microkernels, |microkernel, cubes_per_worker| {
                    AttentionRoutineSettings::HypercubeStreamFragment(
                        HypercubeStreamFragmentAttentionRoutineSettings {
                            microkernel,
                            cubes_per_worker,
                        },
                    )
                })
            }
        }
    }
}

fn missing_worker_divisors(
    hw: &Hardware,
    base: &[usize],
    min_factor: usize,
    max_factor: usize,
) -> Vec<usize> {
    let mut added = Vec::new();
    if let Some(workers) = hw.workers() {
        let workers = workers as usize;
        for divisor in min_factor..=workers.min(max_factor) {
            if workers.is_multiple_of(divisor) && !base.contains(&divisor) {
                added.push(divisor);
            }
        }
    }
    added
}

fn with_worker_divisors(
    hw: &Hardware,
    base: &[usize],
    min_factor: usize,
    max_factor: usize,
) -> Vec<usize> {
    let mut factors = base.to_vec();
    factors.extend(missing_worker_divisors(hw, base, min_factor, max_factor));
    factors
}

fn map_per_cube<M: Copy, T>(
    cubes: &[usize],
    microkernels: &[M],
    build: impl Fn(M, NonZeroUsize) -> T,
) -> Vec<T> {
    cubes
        .iter()
        .flat_map(|&cube_count| {
            let count = nonzero_count(cube_count);
            microkernels
                .iter()
                .map(move |&microkernel| (microkernel, count))
        })
        .map(|(microkernel, count)| build(microkernel, count))
        .collect()
}

fn list_hypercube_shuffle_settings(
    hw: &Hardware,
    last_arrival: bool,
    wrap: impl Fn(HypercubeShuffleAttentionRoutineSettings) -> AttentionRoutineSettings,
) -> Vec<AttentionRoutineSettings> {
    if last_arrival && !HypercubeDualContractSettings::supports_last_arrival(hw) {
        return Vec::new();
    }
    let lead = HypercubeShuffleAttentionRoutineSettings::DEFAULT;
    let lead_plane = PlaneShuffleDualContractMicrokernelSettings::DEFAULT;
    let microkernels = HypercubeUnstagedDualContractMicrokernelSettings::DEFAULT.listed();
    let mut base = map_per_cube(
        &[8, 16, 32, 64],
        &microkernels,
        |microkernel, cubes_along_keys| HypercubeShuffleAttentionRoutineSettings {
            microkernel,
            cubes_along_keys,
        },
    );
    base.sort_by_key(|s| *s != lead);
    let with_plane =
        |plane, planes: usize, cubes: usize| HypercubeShuffleAttentionRoutineSettings {
            microkernel: HypercubeUnstagedDualContractMicrokernelSettings {
                cube: CubeUnstagedDualContractMicrokernelSettings {
                    plane,
                    planes_along_keys: nonzero_count(planes),
                    ..lead.microkernel.cube
                },
            },
            cubes_along_keys: nonzero_count(cubes),
        };
    let lead_planes = lead.microkernel.cube.planes_along_keys.get();
    let lead_cubes = lead.cubes_along_keys.get();
    let extra_cubes = [2, 4].map(|cubes| HypercubeShuffleAttentionRoutineSettings {
        cubes_along_keys: nonzero_count(cubes),
        ..lead
    });
    let worker_cubes: Vec<_> = missing_worker_divisors(hw, &[8, 16, 32, 64], 12, 64)
        .into_iter()
        .flat_map(|cubes| {
            [(4, 2), (4, 4)].map(move |(seq_q, planes)| {
                with_plane(
                    PlaneShuffleDualContractMicrokernelSettings {
                        seq_q: nonzero_count(seq_q),
                        units_per_key: nonzero_count(8),
                        keys_in_flight: nonzero_count(4),
                    },
                    planes,
                    cubes,
                )
            })
        })
        .collect();
    let extra_planes = [
        (lead_plane.units_per_key.get(), 1),
        (lead_plane.units_per_key.get(), 8),
        (4, 1),
        (4, 2),
        (4, 4),
        (4, 8),
        (8, 1),
        (8, 8),
    ]
    .map(|(units_per_key, keys_in_flight)| {
        with_plane(
            PlaneShuffleDualContractMicrokernelSettings {
                units_per_key: nonzero_count(units_per_key),
                keys_in_flight: nonzero_count(keys_in_flight),
                ..lead_plane
            },
            lead_planes,
            lead_cubes,
        )
    });
    let compact_regs = hw
        .properties
        .hardware
        .unit_register_count()
        .is_some_and(|regs| regs <= COMPACT_UNIT_REGISTER_COUNT);
    let tail: Vec<_> = match compact_regs {
        true => COMPACT_DEFAULT_Q_GRID
            .iter()
            .map(|&(cubes, planes, keys_in_flight)| {
                with_plane(
                    PlaneShuffleDualContractMicrokernelSettings {
                        units_per_key: nonzero_count(32),
                        keys_in_flight: nonzero_count(keys_in_flight),
                        ..lead_plane
                    },
                    planes,
                    cubes,
                )
            })
            .chain(COMPACT_MULTI_Q_GRID.iter().map(|&(seq_q, cubes, planes)| {
                with_plane(
                    PlaneShuffleDualContractMicrokernelSettings {
                        seq_q: nonzero_count(seq_q),
                        units_per_key: nonzero_count(32),
                        keys_in_flight: nonzero_count(2),
                    },
                    planes,
                    cubes,
                )
            }))
            .collect(),
        false => vec![with_plane(
            PlaneShuffleDualContractMicrokernelSettings {
                units_per_key: nonzero_count(32),
                ..lead_plane
            },
            lead_planes,
            lead_cubes,
        )],
    };
    base.into_iter()
        .chain(extra_cubes)
        .chain(worker_cubes)
        .chain(extra_planes)
        .chain(tail)
        .map(wrap)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubek_std::devices;

    #[test]
    fn with_worker_divisors_adds_missing_wave_factors_without_duplicates() {
        let with_workers = |workers| {
            let mut hw = devices::strix_halo();
            std::sync::Arc::make_mut(&mut hw.properties)
                .hardware
                .num_streaming_multiprocessors = workers;
            hw
        };
        let la_base = &[8, 4, 2, 3, 6, 7, 10, 12, 16, 24, 32];
        assert_eq!(
            with_worker_divisors(&with_workers(Some(30)), la_base, 12, 32),
            vec![8, 4, 2, 3, 6, 7, 10, 12, 16, 24, 32, 15, 30]
        );
        assert_eq!(
            missing_worker_divisors(&with_workers(Some(30)), &[8, 16, 32, 64], 12, 64),
            vec![15, 30]
        );
        assert_eq!(
            with_worker_divisors(&with_workers(Some(24)), la_base, 12, 32),
            la_base
        );
        assert_eq!(
            with_worker_divisors(&with_workers(Some(36)), la_base, 12, 32),
            vec![8, 4, 2, 3, 6, 7, 10, 12, 16, 24, 32, 18]
        );
        assert_eq!(
            with_worker_divisors(&with_workers(None), la_base, 12, 32),
            la_base
        );
    }
}
