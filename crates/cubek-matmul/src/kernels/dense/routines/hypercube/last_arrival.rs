//! Settings, workspace sizing, and listing for hypercube last-arrival staged matmul
//! ([`HypercubeLastArrivalMatmulRoutineSettings`]).

use crate::kernels::dense::routines::cube::{
    CubeStagedMatmulRoutineSettings, StagedShape, block_scaled_hypercube_settings,
    first_served_block_scaled_hypercube_settings, supports_multi_stage,
};
use crate::kernels::{MatmulRoutineProblem, MatmulWorkspaceBytes};
use core::num::NonZeroUsize;
use cubecl::tile::launch::Decline;
use cubecl::tile::stage::Pipelining;
use cubek_compose::settings::{
    HypercubeCompositionSettings, HypercubeTiledContractSettings, ScopeSettings,
};
use cubek_compose::{PreparedLaunch, WorkspacePolicy};
use cubek_microkernel::matmul::hypercube::HypercubeStagedMatmulMicrokernelSettings;
use cubek_std::Hardware;

/// Settings for hypercube-scope last-arrival staged matmul.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HypercubeLastArrivalMatmulRoutineSettings {
    /// What each cube runs over its part of a tile: a tile several runs share is a tile cut along
    /// `K` between them.
    pub microkernel: HypercubeStagedMatmulMicrokernelSettings,
    /// Cubes the grid holds for every worker of the device.
    pub cubes_per_worker: NonZeroUsize,
}

impl HypercubeLastArrivalMatmulRoutineSettings {
    /// The staged cube's own box, four cubes a worker.
    pub const DEFAULT: Self = Self {
        microkernel: HypercubeStagedMatmulMicrokernelSettings::CUBE_BOX,
        cubes_per_worker: NonZeroUsize::new(4).unwrap(),
    };

    /// Whether its cubes can meet on `hw`: one cube's stores reach another within a launch, and
    /// the device says it has at least one worker, the count its grid is sized by.
    pub fn runs_on(hw: &Hardware) -> bool {
        hw.properties.features.device_memory_scope
            && hw.workers().is_some_and(|workers| workers > 0)
    }

    /// Converts these settings into the [`ScopeSettings`] accepted by `cubek-compose`.
    pub const fn scope_settings(self) -> ScopeSettings {
        ScopeSettings::Hypercube(HypercubeCompositionSettings {
            contract: Some(HypercubeTiledContractSettings::Staged {
                microkernel: self.microkernel,
                cubes_per_worker_count: self.cubes_per_worker,
            }),
            ..HypercubeCompositionSettings::DEFAULT
        })
    }

    /// Lists every float hypercube last-arrival setting worth racing on `hw`.
    pub fn list(hw: &Hardware) -> Vec<Self> {
        if !Self::runs_on(hw) {
            return Vec::new();
        }
        let lead = Self::DEFAULT;
        let counts = [1, 2].map(|cubes| Self {
            cubes_per_worker: NonZeroUsize::new(cubes).unwrap(),
            ..lead
        });
        let boxes = [
            HypercubeStagedMatmulMicrokernelSettings::CUBE_BOX.pipelined(Pipelining::DOUBLE),
            HypercubeStagedMatmulMicrokernelSettings::CUBE_BOX_DEEP,
        ]
        .map(|microkernel| Self {
            microkernel,
            ..lead
        });
        let prefetched = [2, 4].map(|cubes| Self {
            microkernel: lead.microkernel.pipelined(Pipelining::DOUBLE),
            cubes_per_worker: NonZeroUsize::new(cubes).unwrap(),
        });
        [lead]
            .into_iter()
            .chain(counts)
            .chain(boxes)
            .chain(prefetched)
            .collect()
    }

    /// Lists every packed hypercube last-arrival setting worth racing on `hw`.
    pub fn packed_list(hw: &Hardware) -> Vec<Self> {
        if !Self::runs_on(hw) {
            return Vec::new();
        }
        let mut cubes = Vec::new();
        for cube in CubeStagedMatmulRoutineSettings::packed_list(hw)
            .into_iter()
            .map(|settings| settings.microkernel)
            .filter(|cube| cube.planes_along_k == NonZeroUsize::MIN)
        {
            if !cubes.contains(&cube) {
                cubes.push(cube);
            }
        }
        cubes
            .into_iter()
            .flat_map(|cube| {
                PACKED_CUBES_PER_WORKER.map(|cubes| Self {
                    microkernel: HypercubeStagedMatmulMicrokernelSettings { cube },
                    cubes_per_worker: NonZeroUsize::new(cubes).expect("a count of cubes"),
                })
            })
            .collect()
    }

    /// Lists few-row split-K packed settings on `hw`.
    pub fn packed_one_step_list(hw: &Hardware) -> Vec<Self> {
        if !Self::runs_on(hw) {
            return Vec::new();
        }
        let supports_multi_stage = supports_multi_stage(hw);
        let mut cubes = Vec::new();
        for cube in CubeStagedMatmulRoutineSettings::packed_one_step_list()
            .into_iter()
            .map(|settings| settings.microkernel)
            .filter(|cube| {
                cube.planes_along_k == NonZeroUsize::MIN
                    && (supports_multi_stage || cube.pipelining == Pipelining::SINGLE)
            })
        {
            if !cubes.contains(&cube) {
                cubes.push(cube);
            }
        }
        cubes
            .into_iter()
            .flat_map(|cube| {
                [2usize, 4].map(|cubes| Self {
                    microkernel: HypercubeStagedMatmulMicrokernelSettings { cube },
                    cubes_per_worker: NonZeroUsize::new(cubes).expect("a count of cubes"),
                })
            })
            .collect()
    }

    /// Lists every block-scaled hypercube last-arrival setting worth racing on `hw`.
    pub fn block_scaled_list(hw: &Hardware) -> Vec<Self> {
        if !Self::runs_block_scaled_on(hw) {
            return Vec::new();
        }
        let mut listed = Vec::new();
        for (shapes, cubes_per_worker) in BLOCK_SCALED_GROUPS {
            for setting in block_scaled_hypercube_settings(hw, shapes, cubes_per_worker) {
                if !listed.contains(&setting) {
                    listed.push(setting);
                }
            }
        }
        listed
    }

    /// Lazily probes block-scaled hypercube settings in [`block_scaled_list`](Self::block_scaled_list)
    /// order, stopping on the first setting that prepares `problem` on `hw`.
    pub(crate) fn first_served_block_scaled(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
        workspace: WorkspacePolicy,
    ) -> Result<Option<(Self, PreparedLaunch)>, Decline> {
        if !Self::runs_block_scaled_on(hw) {
            return Ok(None);
        }
        for (shapes, cubes_per_worker) in BLOCK_SCALED_GROUPS {
            if let Some(found) = first_served_block_scaled_hypercube_settings(
                hw,
                shapes,
                cubes_per_worker,
                |settings| {
                    PreparedLaunch::prepare_composable_with_workspace(
                        hw,
                        problem,
                        &settings.scope_settings(),
                        workspace,
                    )
                    .map(|prepared| (*settings, prepared))
                },
            )? {
                return Ok(Some(found));
            }
        }
        Ok(None)
    }

    /// Required scratch workspace bytes for `settings` on `hw` for `problem`, or `None` if
    /// `settings` declines `problem` even with an unbounded workspace.
    pub fn workspace_bytes(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
        settings: &Self,
    ) -> Option<MatmulWorkspaceBytes> {
        let prepared = PreparedLaunch::prepare_composable_with_workspace(
            hw,
            problem,
            &settings.scope_settings(),
            WorkspacePolicy::Unbounded,
        )
        .ok()?;
        let layout = prepared.workspace_layout()?;
        Some(MatmulWorkspaceBytes {
            partials_bytes: layout.partials_bytes as u64,
            arrivals_bytes: layout.arrivals_bytes as u64,
        })
    }

    /// Upper bound on workspace bytes across every staged last-arrival setting raced on `hw` for
    /// `problem`, or `None` if no setting admits `problem`.
    pub fn max_workspace_bytes(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
    ) -> Option<MatmulWorkspaceBytes> {
        let mut settings = match problem.is_packed() {
            true => Self::packed_list(hw),
            false => Self::list(hw),
        };
        if problem.is_both_packed() {
            settings.extend(Self::block_scaled_list(hw));
        }
        settings
            .iter()
            .filter_map(|setting| Self::workspace_bytes(hw, problem, setting))
            .reduce(MatmulWorkspaceBytes::max)
    }
}

impl HypercubeLastArrivalMatmulRoutineSettings {
    fn runs_block_scaled_on(hw: &Hardware) -> bool {
        hw.bulk_tensor_copy() && Self::runs_on(hw)
    }
}

impl core::fmt::Display for HypercubeLastArrivalMatmulRoutineSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "hypercube-last-arrival-matmul {} cubes_per_worker={}",
            self.microkernel, self.cubes_per_worker
        )
    }
}

const PACKED_CUBES_PER_WORKER: [usize; 3] = [1, 2, 4];

const BLOCK_SCALED_LOW_M_SHAPES: [StagedShape; 7] = [
    StagedShape {
        steps: (1, 2, 1),
        planes: (1, 4),
        planes_along_k: 1,
        pipelining: Pipelining::QUAD,
    },
    StagedShape {
        steps: (1, 1, 1),
        planes: (1, 4),
        planes_along_k: 1,
        pipelining: Pipelining::QUAD,
    },
    StagedShape {
        steps: (1, 1, 1),
        planes: (1, 2),
        planes_along_k: 1,
        pipelining: Pipelining::QUAD,
    },
    StagedShape {
        steps: (1, 4, 1),
        planes: (1, 4),
        planes_along_k: 1,
        pipelining: Pipelining::TRIPLE,
    },
    StagedShape {
        steps: (2, 2, 1),
        planes: (1, 4),
        planes_along_k: 1,
        pipelining: Pipelining::QUAD,
    },
    StagedShape {
        steps: (2, 1, 1),
        planes: (1, 4),
        planes_along_k: 1,
        pipelining: Pipelining::QUAD,
    },
    StagedShape {
        steps: (2, 4, 1),
        planes: (1, 4),
        planes_along_k: 1,
        pipelining: Pipelining::TRIPLE,
    },
];

const BLOCK_SCALED_COMPACT_TALL_SHAPES: [StagedShape; 2] = [
    StagedShape {
        steps: (2, 1, 1),
        planes: (2, 2),
        planes_along_k: 1,
        pipelining: Pipelining::QUAD,
    },
    StagedShape {
        steps: (2, 2, 1),
        planes: (2, 2),
        planes_along_k: 1,
        pipelining: Pipelining::QUAD,
    },
];

const BLOCK_SCALED_TALL_SHAPES: [StagedShape; 9] = [
    StagedShape {
        steps: (2, 2, 1),
        planes: (2, 4),
        planes_along_k: 1,
        pipelining: Pipelining::QUAD,
    },
    StagedShape {
        steps: (2, 4, 1),
        planes: (2, 4),
        planes_along_k: 1,
        pipelining: Pipelining::TRIPLE,
    },
    StagedShape {
        steps: (2, 1, 1),
        planes: (2, 4),
        planes_along_k: 1,
        pipelining: Pipelining::QUAD,
    },
    StagedShape {
        steps: (2, 4, 1),
        planes: (2, 2),
        planes_along_k: 1,
        pipelining: Pipelining::QUAD,
    },
    StagedShape {
        steps: (2, 2, 1),
        planes: (2, 2),
        planes_along_k: 1,
        pipelining: Pipelining::QUAD,
    },
    StagedShape {
        steps: (1, 4, 1),
        planes: (2, 4),
        planes_along_k: 1,
        pipelining: Pipelining::TRIPLE,
    },
    StagedShape {
        steps: (4, 2, 1),
        planes: (2, 4),
        planes_along_k: 1,
        pipelining: Pipelining::TRIPLE,
    },
    StagedShape {
        steps: (2, 4, 1),
        planes: (4, 2),
        planes_along_k: 1,
        pipelining: Pipelining::TRIPLE,
    },
    StagedShape {
        steps: (2, 8, 1),
        planes: (2, 2),
        planes_along_k: 1,
        pipelining: Pipelining::TRIPLE,
    },
];

const BLOCK_SCALED_WIDE_SHAPES: [StagedShape; 6] = [
    StagedShape {
        steps: (1, 4, 1),
        planes: (2, 4),
        planes_along_k: 1,
        pipelining: Pipelining::QUAD,
    },
    StagedShape {
        steps: (2, 4, 1),
        planes: (2, 4),
        planes_along_k: 1,
        pipelining: Pipelining::QUAD,
    },
    StagedShape {
        steps: (4, 4, 1),
        planes: (2, 4),
        planes_along_k: 1,
        pipelining: Pipelining::TRIPLE,
    },
    StagedShape {
        steps: (4, 4, 1),
        planes: (2, 4),
        planes_along_k: 1,
        pipelining: Pipelining::QUAD,
    },
    StagedShape {
        steps: (2, 8, 1),
        planes: (4, 2),
        planes_along_k: 1,
        pipelining: Pipelining::TRIPLE,
    },
    StagedShape {
        steps: (2, 8, 1),
        planes: (4, 2),
        planes_along_k: 1,
        pipelining: Pipelining::QUAD,
    },
];

const BLOCK_SCALED_CUBES_PER_WORKER: [usize; 2] = [4, 2];
const BLOCK_SCALED_COMPACT_TALL_CUBES_PER_WORKER: [usize; 2] = [4, 2];
const BLOCK_SCALED_TALL_CUBES_PER_WORKER: [usize; 2] = [2, 1];
const BLOCK_SCALED_WIDE_CUBES_PER_WORKER: [usize; 1] = [1];
const BLOCK_SCALED_GROUPS: [(&[StagedShape], &[usize]); 4] = [
    (&BLOCK_SCALED_LOW_M_SHAPES, &BLOCK_SCALED_CUBES_PER_WORKER),
    (
        &BLOCK_SCALED_COMPACT_TALL_SHAPES,
        &BLOCK_SCALED_COMPACT_TALL_CUBES_PER_WORKER,
    ),
    (
        &BLOCK_SCALED_TALL_SHAPES,
        &BLOCK_SCALED_TALL_CUBES_PER_WORKER,
    ),
    (
        &BLOCK_SCALED_WIDE_SHAPES,
        &BLOCK_SCALED_WIDE_CUBES_PER_WORKER,
    ),
];
