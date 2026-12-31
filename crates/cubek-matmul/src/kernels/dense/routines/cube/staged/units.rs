//! Settings and listing for cube-scope staged matmul ([`CubeStagedMatmulRoutineSettings`]).

use super::block_scaled::{BlockScaledSettingProber, StagedShape};
use crate::kernels::{CUBE_STRIPS, CubeOrderLabel, MatmulRoutineProblem};
use cubecl::tile::Scratch;
use cubecl::tile::launch::Decline;
use cubecl::tile::space::CubeOrder;
use cubecl::tile::stage::{Pipelining, StagedOperands};
use cubek_compose::PreparedLaunch;
use cubek_compose::settings::{
    CubeCompositionSettings, CubeFillEngineKind, CubeTiledContractSettings, CubeTiledStoreKind,
    ScopeSettings,
};
use cubek_microkernel::matmul::cube::{
    CubeStagedMatmulMicrokernel, CubeStagedMatmulMicrokernelSettings, MatmulPlaneLayout,
};
use cubek_microkernel::matmul::plane::{
    PlaneFragmentDecoding, PlaneFragmentMatmulMicrokernel, PlaneFragmentMatmulMicrokernelSettings,
};
use cubek_std::Hardware;
use cubek_std::microkernel::{Microkernel, StageLayout};

/// Settings for cube-scope staged matmul over shared memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedMatmulRoutineSettings {
    pub microkernel: CubeStagedMatmulMicrokernelSettings,
    pub cube_order: CubeOrder,
}

impl CubeStagedMatmulRoutineSettings {
    pub const DEFAULT: Self = Self {
        microkernel: CubeStagedMatmulMicrokernelSettings::DEFAULT,
        cube_order: CubeOrder::RowMajor,
    };

    /// The lead against a packed input ([`CubeStagedMatmulMicrokernelSettings::PACKED`]), its cubes in
    /// the grid's order.
    pub const PACKED: Self = Self {
        microkernel: CubeStagedMatmulMicrokernelSettings::PACKED,
        cube_order: CubeOrder::RowMajor,
    };

    /// One tile a cube, four planes splitting its `K`
    /// ([`CubeStagedMatmulMicrokernelSettings::SPLIT_ALONG_K`]), its cubes in the grid's order.
    pub const SPLIT_ALONG_K: Self = Self {
        microkernel: CubeStagedMatmulMicrokernelSettings::SPLIT_ALONG_K,
        cube_order: CubeOrder::RowMajor,
    };

    /// Steps of `K` a stage decoding a packed input holds.
    pub const PACKED_STAGE_STEPS: [usize; 2] = [4, 2];

    /// `microkernel`'s settings, its cubes in the grid's order.
    pub const fn on_grid(microkernel: CubeStagedMatmulMicrokernelSettings) -> Self {
        Self {
            microkernel,
            cube_order: CubeOrder::RowMajor,
        }
    }

    /// Converts these settings into the [`ScopeSettings`] accepted by `cubek-compose`.
    pub const fn scope_settings(self) -> ScopeSettings {
        ScopeSettings::Cube(CubeCompositionSettings {
            tiled_contract: Some(CubeTiledContractSettings::Staged {
                microkernel: self.microkernel,
                fill_engine: CubeFillEngineKind::Auto,
                filling_planes_count: 0,
                store: CubeTiledStoreKind::Fragments,
                cube_order: self.cube_order,
            }),
            ..CubeCompositionSettings::DEFAULT
        })
    }

    /// Lists every float cube-staged configuration worth racing on `hw`.
    pub fn list(hw: &Hardware) -> Vec<Self> {
        let [along_m, _] = CUBE_STRIPS;
        let on_grid = CubeStagedMatmulMicrokernel::settings(hw)
            .into_iter()
            .map(Self::on_grid);
        let rows_in_order_on_2x2 = CubeStagedMatmulMicrokernelSettings {
            stage_layout: StageLayout::Blocks,
            ..CubeStagedMatmulMicrokernelSettings::boxed(
                PlaneFragmentMatmulMicrokernelSettings::DEFAULT,
                MatmulPlaneLayout::new(2, 2),
            )
        };
        let in_strips = [
            Self {
                cube_order: along_m,
                ..Self::DEFAULT
            },
            Self {
                microkernel: rows_in_order_on_2x2,
                cube_order: along_m,
            },
        ]
        .into_iter()
        .chain(CUBE_STRIPS.map(|cube_order| Self {
            cube_order,
            ..Self::SPLIT_ALONG_K
        }));
        let copied = copied_settings()
            .into_iter()
            .filter(|_| hw.unit_async_copy());
        let landed = landed_settings()
            .into_iter()
            .filter(|_| hw.bulk_tensor_copy());
        let mut listed = Vec::new();
        for settings in on_grid.chain(in_strips).chain(copied).chain(landed) {
            if !listed.contains(&settings) {
                listed.push(settings);
            }
        }
        listed
    }

    /// Lists compact few-row packed cube-staged configurations.
    pub fn packed_one_step_list() -> Vec<Self> {
        #[derive(Clone, Copy)]
        struct CompactFewRowsShape {
            steps: (usize, usize),
            planes: (usize, usize),
            along_k: usize,
            stage_steps: usize,
            pipelining: Pipelining,
        }
        const SINGLE: Pipelining = Pipelining::SINGLE;
        const DOUBLE: Pipelining = Pipelining::DOUBLE;
        const COMPACT_FEW_ROWS: [CompactFewRowsShape; 28] = [
            CompactFewRowsShape {
                steps: (1, 2),
                planes: (1, 2),
                along_k: 4,
                stage_steps: 1,
                pipelining: SINGLE,
            },
            CompactFewRowsShape {
                steps: (1, 2),
                planes: (1, 1),
                along_k: 8,
                stage_steps: 1,
                pipelining: SINGLE,
            },
            CompactFewRowsShape {
                steps: (1, 2),
                planes: (1, 1),
                along_k: 8,
                stage_steps: 1,
                pipelining: DOUBLE,
            },
            CompactFewRowsShape {
                steps: (1, 4),
                planes: (1, 1),
                along_k: 4,
                stage_steps: 1,
                pipelining: SINGLE,
            },
            CompactFewRowsShape {
                steps: (1, 4),
                planes: (1, 2),
                along_k: 4,
                stage_steps: 1,
                pipelining: SINGLE,
            },
            CompactFewRowsShape {
                steps: (1, 2),
                planes: (1, 4),
                along_k: 2,
                stage_steps: 1,
                pipelining: SINGLE,
            },
            CompactFewRowsShape {
                steps: (1, 4),
                planes: (1, 1),
                along_k: 8,
                stage_steps: 1,
                pipelining: SINGLE,
            },
            CompactFewRowsShape {
                steps: (1, 4),
                planes: (1, 2),
                along_k: 2,
                stage_steps: 1,
                pipelining: DOUBLE,
            },
            CompactFewRowsShape {
                steps: (1, 4),
                planes: (1, 4),
                along_k: 1,
                stage_steps: 1,
                pipelining: SINGLE,
            },
            CompactFewRowsShape {
                steps: (1, 4),
                planes: (1, 4),
                along_k: 1,
                stage_steps: 1,
                pipelining: DOUBLE,
            },
            CompactFewRowsShape {
                steps: (1, 4),
                planes: (1, 2),
                along_k: 1,
                stage_steps: 1,
                pipelining: SINGLE,
            },
            CompactFewRowsShape {
                steps: (1, 4),
                planes: (1, 2),
                along_k: 1,
                stage_steps: 1,
                pipelining: DOUBLE,
            },
            CompactFewRowsShape {
                steps: (1, 4),
                planes: (1, 2),
                along_k: 2,
                stage_steps: 1,
                pipelining: SINGLE,
            },
            CompactFewRowsShape {
                steps: (1, 2),
                planes: (1, 4),
                along_k: 1,
                stage_steps: 1,
                pipelining: SINGLE,
            },
            CompactFewRowsShape {
                steps: (1, 2),
                planes: (1, 4),
                along_k: 1,
                stage_steps: 4,
                pipelining: SINGLE,
            },
            CompactFewRowsShape {
                steps: (1, 4),
                planes: (1, 4),
                along_k: 1,
                stage_steps: 2,
                pipelining: SINGLE,
            },
            CompactFewRowsShape {
                steps: (1, 4),
                planes: (1, 2),
                along_k: 1,
                stage_steps: 4,
                pipelining: SINGLE,
            },
            CompactFewRowsShape {
                steps: (1, 4),
                planes: (1, 2),
                along_k: 2,
                stage_steps: 2,
                pipelining: SINGLE,
            },
            CompactFewRowsShape {
                steps: (1, 2),
                planes: (1, 2),
                along_k: 2,
                stage_steps: 4,
                pipelining: SINGLE,
            },
            CompactFewRowsShape {
                steps: (1, 4),
                planes: (1, 1),
                along_k: 4,
                stage_steps: 2,
                pipelining: SINGLE,
            },
            CompactFewRowsShape {
                steps: (2, 4),
                planes: (1, 1),
                along_k: 4,
                stage_steps: 1,
                pipelining: SINGLE,
            },
            CompactFewRowsShape {
                steps: (2, 4),
                planes: (1, 1),
                along_k: 2,
                stage_steps: 2,
                pipelining: SINGLE,
            },
            CompactFewRowsShape {
                steps: (2, 4),
                planes: (1, 1),
                along_k: 4,
                stage_steps: 2,
                pipelining: SINGLE,
            },
            CompactFewRowsShape {
                steps: (2, 4),
                planes: (1, 4),
                along_k: 1,
                stage_steps: 1,
                pipelining: SINGLE,
            },
            CompactFewRowsShape {
                steps: (2, 2),
                planes: (1, 2),
                along_k: 2,
                stage_steps: 2,
                pipelining: SINGLE,
            },
            CompactFewRowsShape {
                steps: (2, 2),
                planes: (1, 4),
                along_k: 2,
                stage_steps: 2,
                pipelining: SINGLE,
            },
            CompactFewRowsShape {
                steps: (2, 4),
                planes: (1, 1),
                along_k: 8,
                stage_steps: 1,
                pipelining: SINGLE,
            },
            CompactFewRowsShape {
                steps: (2, 4),
                planes: (1, 2),
                along_k: 2,
                stage_steps: 2,
                pipelining: SINGLE,
            },
        ];

        let mut settings = Vec::new();
        for ring in [Pipelining::SINGLE, Pipelining::TRIPLE] {
            for (steps, planes) in PACKED_ONE_STEP_BOXES {
                for along_k in PACKED_ONE_STEP_PLANES_ALONG_K {
                    settings.push(Self::on_grid(
                        CubeStagedMatmulMicrokernelSettings::in_steps(steps, planes, ring)
                            .split_along_k(along_k)
                            .stage_steps(Self::PACKED_STAGE_STEPS[0]),
                    ));
                }
            }
        }
        for shape in COMPACT_FEW_ROWS {
            let candidate = Self::on_grid(
                CubeStagedMatmulMicrokernelSettings::in_steps(
                    shape.steps,
                    shape.planes,
                    shape.pipelining,
                )
                .split_along_k(shape.along_k)
                .stage_steps(shape.stage_steps),
            );
            if !settings.contains(&candidate) {
                settings.push(candidate);
            }
        }
        settings
    }

    /// Lists group-row packed cube-staged configurations.
    pub fn packed_group_list() -> Vec<Self> {
        PACKED_GROUP_BOXES
            .map(|(steps, planes)| {
                Self::on_grid(
                    CubeStagedMatmulMicrokernelSettings::in_steps(
                        steps,
                        planes,
                        Pipelining::SINGLE,
                    )
                    .stage_steps(Self::PACKED_STAGE_STEPS[0]),
                )
            })
            .to_vec()
    }

    /// Lists every packed cube-staged configuration worth racing on `hw`.
    pub fn packed_list(hw: &Hardware) -> Vec<Self> {
        let supports_multi_stage = Self::supports_multi_stage(hw);
        let (pipelinings, strip_pipelinings): (&[Pipelining], &[Pipelining]) =
            match supports_multi_stage {
                true => (
                    &[Pipelining::SINGLE, Pipelining::DOUBLE, Pipelining::TRIPLE],
                    &[Pipelining::DOUBLE, Pipelining::TRIPLE],
                ),
                false => (&[Pipelining::SINGLE], &[Pipelining::SINGLE]),
            };
        let boxed = pipelinings
            .iter()
            .copied()
            .flat_map(|pipelining| {
                PACKED_BOXES.map(|(steps, planes)| {
                    CubeStagedMatmulMicrokernelSettings::in_steps(steps, planes, pipelining)
                })
            })
            .flat_map(|settings| Self::PACKED_STAGE_STEPS.map(|steps| settings.stage_steps(steps)));
        let one_step_stage = PACKED_ONE_STEP_STAGE
            .into_iter()
            .filter(|(_, _, pipelining)| supports_multi_stage || *pipelining == Pipelining::SINGLE)
            .map(|(steps, planes, pipelining)| {
                CubeStagedMatmulMicrokernelSettings::in_steps(steps, planes, pipelining)
                    .stage_steps(1)
            });
        let one_step = Self::packed_one_step_list()
            .into_iter()
            .map(|settings| settings.microkernel)
            .filter(|settings| supports_multi_stage || settings.pipelining == Pipelining::SINGLE);
        let decodes = Self::decodes_in_registers(hw);
        let widest = Self::STORED_WIDEST
            .into_iter()
            .chain(STORED_TALL)
            .chain(DECODED_WIDEST_ONE_STEP)
            .filter(|_| decodes);
        let stored = Self::STORED.into_iter().chain(widest);
        let mut staged = vec![CubeStagedMatmulMicrokernelSettings::PACKED];
        for candidate in boxed.chain(one_step_stage).chain(one_step).chain(stored) {
            if !staged.contains(&candidate) {
                staged.push(candidate);
            }
        }
        let strip_boxed = strip_pipelinings
            .iter()
            .copied()
            .flat_map(|pipelining| {
                PACKED_STRIP_BOXES.map(|(steps, planes)| {
                    CubeStagedMatmulMicrokernelSettings::in_steps(steps, planes, pipelining)
                })
            })
            .flat_map(|settings| Self::PACKED_STAGE_STEPS.map(|steps| settings.stage_steps(steps)));
        let strip_compact = PACKED_STRIP_COMPACT
            .into_iter()
            .filter(|&(_, _, pipelining, _)| {
                supports_multi_stage || pipelining == Pipelining::SINGLE
            })
            .map(|(steps, planes, pipelining, stage_steps)| {
                CubeStagedMatmulMicrokernelSettings::in_steps(steps, planes, pipelining)
                    .stage_steps(stage_steps)
            });
        let strip_stored = core::iter::once(Self::STORED[0])
            .chain(core::iter::once(Self::STORED_WIDEST[0]).filter(|_| decodes));
        let in_strips = strip_boxed
            .chain(strip_compact)
            .chain(strip_stored)
            .flat_map(|microkernel| {
                CUBE_STRIPS.map(|cube_order| Self {
                    microkernel,
                    cube_order,
                })
            });
        let [along_m, _] = CUBE_STRIPS;
        let lhs_in_place = PACKED_IN_PLACE_BOXES
            .into_iter()
            .flat_map(|(steps, planes)| {
                PACKED_IN_PLACE_PIPELININGS.map(|pipelining| {
                    CubeStagedMatmulMicrokernelSettings::in_steps(steps, planes, pipelining)
                        .staging(StagedOperands::Rhs)
                })
            })
            .flat_map(|settings| Self::PACKED_STAGE_STEPS.map(|steps| settings.stage_steps(steps)))
            .flat_map(|microkernel| {
                [CubeOrder::RowMajor, along_m].map(|cube_order| Self {
                    microkernel,
                    cube_order,
                })
            })
            .filter(|_| hw.contracts_fp8_in_registers());
        let mut listed = Vec::new();
        for settings in staged
            .into_iter()
            .map(Self::on_grid)
            .chain(in_strips)
            .chain(lhs_in_place)
        {
            if !listed.contains(&settings) {
                listed.push(settings);
            }
        }
        listed
    }

    /// Lists every block-scaled cube-staged configuration fitting shared memory and registers on
    /// `hw`.
    pub fn block_scaled_list(hw: &Hardware) -> Vec<Self> {
        let shapes = block_scaled_shapes(hw);
        BlockScaledSettingProber::probe_cube_staged(hw, &shapes, Self::on_grid, |settings| {
            settings.scope_settings()
        })
    }
}

impl CubeStagedMatmulRoutineSettings {
    pub(crate) const STORED: [CubeStagedMatmulMicrokernelSettings; 3] = [
        CubeStagedMatmulMicrokernelSettings::stored((4, 4, 4), (1, 4), Pipelining::TRIPLE),
        CubeStagedMatmulMicrokernelSettings::stored((2, 4, 4), (2, 2), Pipelining::TRIPLE),
        CubeStagedMatmulMicrokernelSettings::stored((4, 2, 4), (1, 8), Pipelining::DOUBLE),
    ];

    pub(crate) const STORED_WIDEST: [CubeStagedMatmulMicrokernelSettings; 3] = [
        Self::stored_draining((4, 4, 2), (2, 4), Pipelining::DOUBLE),
        Self::stored_draining((4, 4, 4), (2, 4), Pipelining::DOUBLE),
        Self::stored_draining((4, 4, 1), (2, 4), Pipelining::DOUBLE),
    ];

    pub(crate) fn boxed_microkernel(
        (along_m, along_n, depth): (usize, usize, usize),
        (planes_m, planes_n): (usize, usize),
    ) -> CubeStagedMatmulMicrokernelSettings {
        CubeStagedMatmulMicrokernelSettings::boxed(
            PlaneFragmentMatmulMicrokernelSettings::grid(along_m, along_n, depth),
            MatmulPlaneLayout::new(planes_m, planes_n),
        )
    }

    pub(crate) const fn stored_draining(
        fragments: (usize, usize, usize),
        planes: (usize, usize),
        pipelining: Pipelining,
    ) -> CubeStagedMatmulMicrokernelSettings {
        CubeStagedMatmulMicrokernelSettings {
            scratch: Scratch::None,
            ..CubeStagedMatmulMicrokernelSettings::stored(fragments, planes, pipelining)
        }
    }

    pub(crate) fn decodes_in_registers(hw: &Hardware) -> bool {
        match PlaneFragmentMatmulMicrokernel::decoding_on(hw) {
            PlaneFragmentDecoding::EachCodeOnce | PlaneFragmentDecoding::EachCodeRepeated => {
                !hw.unit_async_copy()
            }
            PlaneFragmentDecoding::Unoffered => false,
        }
    }

    pub(crate) fn supports_multi_stage(hw: &Hardware) -> bool {
        hw.unit_async_copy() || hw.bulk_tensor_copy() || hw.shared_memory_budget() > 32 * 1024
    }

    /// Lazily probes block-scaled cube-staged settings in [`block_scaled_list`](Self::block_scaled_list)
    /// order, returning the first setting that prepares `problem` on `hw`.
    pub(crate) fn first_served_block_scaled(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
    ) -> Result<Option<(Self, PreparedLaunch)>, Decline> {
        let shapes = block_scaled_shapes(hw);
        BlockScaledSettingProber::probe_first_cube_staged(
            hw,
            &shapes,
            Self::on_grid,
            |settings| settings.scope_settings(),
            |settings| {
                PreparedLaunch::prepare_composable(hw, problem, &settings.scope_settings())
                    .map(|prepared| (*settings, prepared))
            },
        )
    }
}

impl core::fmt::Display for CubeStagedMatmulRoutineSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "cube-staged-matmul {}{}",
            self.microkernel,
            CubeOrderLabel(self.cube_order)
        )
    }
}

const STORED_TALL: [CubeStagedMatmulMicrokernelSettings; 3] = [
    CubeStagedMatmulRoutineSettings::stored_draining((8, 2, 2), (1, 8), Pipelining::DOUBLE),
    CubeStagedMatmulRoutineSettings::stored_draining((8, 2, 2), (1, 4), Pipelining::DOUBLE),
    CubeStagedMatmulRoutineSettings::stored_draining((8, 2, 2), (2, 4), Pipelining::DOUBLE),
];

const DECODED_WIDEST_ONE_STEP: [CubeStagedMatmulMicrokernelSettings; 1] =
    [CubeStagedMatmulMicrokernelSettings::in_steps(
        (4, 4),
        (2, 4),
        Pipelining::DOUBLE,
    )];

const PACKED_BOXES: [((usize, usize), (usize, usize)); 15] = [
    ((4, 2), (2, 4)),
    ((4, 4), (2, 2)),
    ((4, 4), (4, 2)),
    ((4, 4), (4, 1)),
    ((4, 4), (1, 4)),
    ((4, 4), (1, 2)),
    ((8, 1), (1, 2)),
    ((4, 2), (1, 2)),
    ((4, 2), (2, 2)),
    ((4, 2), (4, 1)),
    ((8, 2), (4, 1)),
    ((8, 1), (2, 2)),
    ((8, 1), (4, 2)),
    ((4, 4), (2, 4)),
    ((4, 2), (1, 4)),
];

const PACKED_IN_PLACE_BOXES: [((usize, usize), (usize, usize)); 4] = [
    ((4, 4), (4, 2)),
    ((8, 2), (4, 2)),
    ((4, 4), (4, 1)),
    ((8, 2), (4, 1)),
];

const PACKED_IN_PLACE_PIPELININGS: [Pipelining; 2] = [Pipelining::SINGLE, Pipelining::DOUBLE];

const PACKED_ONE_STEP_BOXES: [((usize, usize), (usize, usize)); 3] =
    [((1, 1), (1, 1)), ((1, 1), (1, 2)), ((1, 1), (1, 4))];

const PACKED_GROUP_BOXES: [((usize, usize), (usize, usize)); 3] =
    [((2, 2), (1, 2)), ((2, 2), (1, 4)), ((2, 4), (1, 2))];

const PACKED_ONE_STEP_PLANES_ALONG_K: [usize; 2] = [4, 8];

const PACKED_STRIP_BOXES: [((usize, usize), (usize, usize)); 3] =
    [((4, 4), (2, 4)), ((4, 4), (4, 2)), ((4, 2), (2, 4))];

#[allow(clippy::type_complexity)]
const PACKED_STRIP_COMPACT: [((usize, usize), (usize, usize), Pipelining, usize); 2] = [
    ((4, 4), (1, 4), Pipelining::SINGLE, 4),
    ((4, 4), (1, 4), Pipelining::DOUBLE, 2),
];

#[allow(clippy::type_complexity)]
const PACKED_ONE_STEP_STAGE: [((usize, usize), (usize, usize), Pipelining); 10] = [
    ((4, 4), (2, 2), Pipelining::DOUBLE),
    ((4, 4), (2, 4), Pipelining::DOUBLE),
    ((4, 2), (2, 4), Pipelining::DOUBLE),
    ((4, 4), (1, 2), Pipelining::DOUBLE),
    ((4, 4), (1, 4), Pipelining::SINGLE),
    ((4, 4), (1, 4), Pipelining::DOUBLE),
    ((4, 2), (1, 4), Pipelining::DOUBLE),
    ((4, 2), (1, 2), Pipelining::SINGLE),
    ((4, 8), (2, 2), Pipelining::SINGLE),
    ((8, 4), (2, 4), Pipelining::SINGLE),
];

fn block_scaled_shapes(hw: &Hardware) -> Vec<StagedShape> {
    let shape = |steps, planes, planes_along_k, pipelining| StagedShape {
        steps,
        planes,
        planes_along_k,
        pipelining,
    };
    let (double, triple, quad) = (Pipelining::DOUBLE, Pipelining::TRIPLE, Pipelining::QUAD);
    let copied = [
        shape((4, 4, 1), (2, 4), 1, triple),
        shape((2, 4, 1), (4, 2), 1, double),
        shape((1, 1, 4), (1, 4), 1, double),
        shape((1, 2, 4), (1, 4), 1, double),
        shape((1, 1, 4), (1, 2), 4, double),
        shape((1, 1, 1), (1, 1), 4, double),
        shape((1, 2, 4), (1, 2), 2, double),
        shape((2, 1, 1), (1, 4), 1, double),
        shape((2, 2, 1), (1, 4), 1, double),
    ];
    let landed = [
        shape((4, 8, 1), (4, 2), 1, double),
        shape((2, 8, 1), (4, 2), 1, double),
        shape((2, 4, 1), (2, 2), 1, double),
        shape((1, 1, 1), (1, 4), 1, quad),
        shape((1, 1, 1), (1, 4), 1, triple),
        shape((1, 1, 1), (1, 2), 1, quad),
        shape((1, 2, 1), (1, 4), 1, triple),
        shape((1, 2, 1), (1, 2), 2, triple),
        shape((1, 1, 1), (1, 2), 2, quad),
        shape((2, 1, 1), (1, 4), 1, quad),
        shape((2, 2, 1), (1, 4), 1, quad),
        shape((2, 2, 1), (1, 4), 1, triple),
        shape((2, 4, 1), (1, 4), 1, triple),
        shape((4, 4, 1), (2, 4), 1, triple),
        shape((2, 8, 1), (4, 2), 1, triple),
        shape((2, 1, 1), (1, 2), 2, quad),
        shape((2, 2, 1), (1, 2), 2, triple),
        shape((2, 2, 1), (1, 2), 2, quad),
        shape((2, 1, 1), (2, 2), 2, quad),
        shape((2, 1, 1), (2, 2), 2, triple),
        shape((2, 2, 1), (2, 2), 2, triple),
        shape((2, 2, 1), (2, 2), 2, quad),
        shape((2, 1, 1), (2, 4), 1, quad),
        shape((2, 2, 1), (2, 2), 1, quad),
        shape((2, 2, 1), (2, 4), 1, quad),
        shape((2, 4, 1), (2, 2), 1, quad),
        shape((2, 4, 1), (2, 2), 2, triple),
        shape((2, 4, 1), (2, 4), 1, triple),
        shape((2, 4, 1), (4, 2), 1, triple),
        shape((4, 2, 1), (2, 4), 1, triple),
    ];
    copied
        .into_iter()
        .filter(|_| hw.unit_async_copy())
        .chain(landed.into_iter().filter(|_| hw.bulk_tensor_copy()))
        .collect()
}

fn copied_settings() -> Vec<CubeStagedMatmulRoutineSettings> {
    let lead = CubeStagedMatmulMicrokernelSettings::DEFAULT;
    [
        lead,
        CubeStagedMatmulRoutineSettings::boxed_microkernel((4, 4, 2), (2, 4)),
        CubeStagedMatmulRoutineSettings::boxed_microkernel((4, 4, 2), (2, 2)),
        CubeStagedMatmulRoutineSettings::boxed_microkernel((4, 4, 2), (4, 2)),
        CubeStagedMatmulRoutineSettings::boxed_microkernel((2, 4, 2), (2, 1)),
        CubeStagedMatmulRoutineSettings::boxed_microkernel((2, 4, 2), (2, 2)),
        lead.pipelined(Pipelining::DOUBLE),
    ]
    .map(CubeStagedMatmulRoutineSettings::on_grid)
    .into()
}

fn landed_settings() -> Vec<CubeStagedMatmulRoutineSettings> {
    let (double, triple) = (Pipelining::DOUBLE, Pipelining::TRIPLE);
    [
        ((2, 16, 2), (4, 1), double),
        ((4, 8, 2), (2, 2), triple),
        ((2, 16, 2), (8, 1), double),
        ((2, 16, 2), (4, 2), triple),
    ]
    .map(|(grid, planes, pipelining)| {
        CubeStagedMatmulRoutineSettings::on_grid(
            CubeStagedMatmulRoutineSettings::boxed_microkernel(grid, planes).pipelined(pipelining),
        )
    })
    .into()
}
