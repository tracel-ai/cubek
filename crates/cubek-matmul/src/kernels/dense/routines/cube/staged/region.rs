//! Settings, destination spec ([`MatmulRegionSpec`]), and listing for region-handoff cube-staged
//! matmul ([`CubeStagedRegionMatmulRoutineSettings`]).

use super::block_scaled::{BlockScaledSettingProber, StagedShape};
use super::tma_stored::CubeStagedTmaStoredMatmulRoutineSettings;
use super::units::CubeStagedMatmulRoutineSettings;
use crate::kernels::{CUBE_STRIPS, CubeOrderLabel};
use cubecl::tile::layout::ElemAlignment;
use cubecl::tile::space::CubeOrder;
use cubecl::tile::stage::{Pipelining, StagedOperands};
use cubek_compose::settings::{
    CubeCompositionSettings, CubeFillEngineKind, CubeTiledContractSettings, CubeTiledStoreKind,
    ScopeSettings,
};
use cubek_microkernel::matmul::cube::CubeStagedMatmulMicrokernelSettings;
use cubek_std::Hardware;

/// Destination requirements supplied up front to [`MatmulRegion::prepare`](crate::kernels::MatmulRegion::prepare)
/// so output vectorization and extra shared-memory reservations are validated before launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MatmulRegionSpec {
    /// Row-stride alignment of the destination buffer the consumer writes into.
    pub output_alignment: ElemAlignment,
    /// Byte offset where the destination buffer view starts past its allocation's start.
    pub output_start_bytes: u64,
    /// Additional cube shared memory in bytes reserved by the region consumer (e.g., a cube-local
    /// atomic scratch word).
    pub extra_shared_memory_bytes: usize,
}

impl Default for MatmulRegionSpec {
    fn default() -> Self {
        Self {
            output_alignment: ElemAlignment::ONE,
            output_start_bytes: 0,
            extra_shared_memory_bytes: 0,
        }
    }
}

/// Settings for region-handoff cube-staged matmul.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedRegionMatmulRoutineSettings {
    pub microkernel: CubeStagedMatmulMicrokernelSettings,
    /// Planes set aside to fill the stages beside the planes that contract.
    pub filling_planes: usize,
    pub cube_order: CubeOrder,
}

impl CubeStagedRegionMatmulRoutineSettings {
    /// Converts these settings into the [`ScopeSettings`] accepted by `cubek-compose`.
    pub const fn scope_settings(self) -> ScopeSettings {
        ScopeSettings::Cube(CubeCompositionSettings {
            tiled_contract: Some(CubeTiledContractSettings::Staged {
                microkernel: self.microkernel,
                fill_engine: CubeFillEngineKind::Auto,
                filling_planes_count: self.filling_planes,
                store: CubeTiledStoreKind::Region,
                cube_order: self.cube_order,
            }),
            ..CubeCompositionSettings::DEFAULT
        })
    }

    /// Lists float region-handoff settings worth racing on `hw`.
    pub fn list(hw: &Hardware) -> Vec<Self> {
        let boxed = |grid, planes, pipelining| {
            on_grid(
                CubeStagedMatmulRoutineSettings::boxed_microkernel(grid, planes)
                    .pipelined(pipelining),
            )
        };
        if hw.bulk_tensor_copy() {
            let mut listed =
                CubeStagedTmaStoredMatmulRoutineSettings::whole_box_settings(hw, Self::new);
            for (grid, planes) in [
                ((1, 2, 2), (1, 2)),
                ((1, 2, 2), (1, 4)),
                ((1, 4, 2), (1, 4)),
                ((2, 2, 2), (1, 2)),
                ((2, 2, 2), (1, 4)),
                ((2, 4, 2), (1, 4)),
            ] {
                push_unique(&mut listed, boxed(grid, planes, Pipelining::TRIPLE));
            }
            return listed;
        }
        if !hw.offers_matrix_instruction() {
            return Vec::new();
        }
        [
            ((2, 2, 2), (2, 2)),
            ((2, 4, 2), (2, 2)),
            ((4, 2, 2), (2, 2)),
            ((1, 2, 2), (1, 2)),
            ((1, 2, 2), (1, 4)),
            ((2, 2, 2), (1, 2)),
            ((2, 2, 2), (1, 4)),
        ]
        .into_iter()
        .map(|(grid, planes)| boxed(grid, planes, Pipelining::DOUBLE))
        .collect()
    }

    /// Lists packed (decoded-weight) region-handoff settings on `hw`.
    pub fn packed_list(hw: &Hardware) -> Vec<Self> {
        if !hw.offers_matrix_instruction() {
            return Vec::new();
        }
        let mut listed = Vec::new();
        in_place_packed_settings(hw, &mut listed);
        stored_packed_settings(hw, &mut listed);
        decoded_packed_settings(&mut listed);
        listed
    }

    /// Lists block-scaled region-handoff settings on `hw`.
    pub fn block_scaled_list(hw: &Hardware) -> Vec<Self> {
        let scope_settings = |setting: &Self| setting.scope_settings();
        let shape = |steps, planes, pipelining| StagedShape {
            steps,
            planes,
            planes_along_k: 1,
            pipelining,
        };
        if hw.bulk_tensor_copy() {
            let mut listed =
                CubeStagedTmaStoredMatmulRoutineSettings::block_scaled_whole_box_settings(
                    hw,
                    Self::new,
                    scope_settings,
                );
            let (triple, quad) = (Pipelining::TRIPLE, Pipelining::QUAD);
            let decode_shapes = [
                shape((1, 1, 1), (1, 4), quad),
                shape((1, 1, 1), (1, 4), triple),
                shape((1, 2, 1), (1, 4), quad),
                shape((1, 2, 1), (1, 4), triple),
                shape((1, 4, 1), (1, 4), triple),
                shape((2, 2, 1), (1, 4), triple),
                shape((1, 2, 1), (2, 4), triple),
                shape((2, 4, 1), (1, 4), triple),
                shape((1, 4, 1), (2, 4), triple),
            ];
            for setting in BlockScaledSettingProber::probe_cube_staged(
                hw,
                &decode_shapes,
                on_grid,
                scope_settings,
            ) {
                push_unique(&mut listed, setting);
            }
            return listed;
        }
        if !hw.unit_async_copy() {
            return Vec::new();
        }
        let shapes = [
            shape((4, 4, 1), (2, 4), Pipelining::TRIPLE),
            shape((2, 4, 1), (4, 2), Pipelining::DOUBLE),
            shape((1, 1, 4), (1, 4), Pipelining::DOUBLE),
            shape((1, 2, 4), (1, 4), Pipelining::DOUBLE),
            shape((2, 2, 4), (1, 4), Pipelining::DOUBLE),
            shape((1, 4, 4), (1, 4), Pipelining::DOUBLE),
            shape((2, 4, 4), (1, 4), Pipelining::DOUBLE),
        ];
        BlockScaledSettingProber::probe_cube_staged(hw, &shapes, on_grid, scope_settings)
    }

    /// Lists every region-handoff setting worth racing on `hw` (float, packed, and block-scaled),
    /// deduplicated in order.
    pub fn all_list(hw: &Hardware) -> Vec<Self> {
        let mut listed = Vec::new();
        for setting in Self::list(hw)
            .into_iter()
            .chain(Self::packed_list(hw))
            .chain(Self::block_scaled_list(hw))
        {
            push_unique(&mut listed, setting);
        }
        listed
    }
}

impl CubeStagedRegionMatmulRoutineSettings {
    pub(crate) fn new(
        microkernel: CubeStagedMatmulMicrokernelSettings,
        filling_planes: usize,
        cube_order: CubeOrder,
    ) -> Self {
        Self {
            microkernel,
            filling_planes,
            cube_order,
        }
    }
}

impl core::fmt::Display for CubeStagedRegionMatmulRoutineSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "cube-staged-region-matmul {} filling_planes={}{}",
            self.microkernel,
            self.filling_planes,
            CubeOrderLabel(self.cube_order)
        )
    }
}

fn in_place_packed_settings(
    hw: &Hardware,
    listed: &mut Vec<CubeStagedRegionMatmulRoutineSettings>,
) {
    if !hw.contracts_fp8_in_registers() {
        return;
    }
    const IN_PLACE_BOXES: [((usize, usize), (usize, usize)); 6] = [
        ((4, 2), (2, 4)),
        ((4, 2), (4, 2)),
        ((2, 4), (4, 2)),
        ((4, 2), (2, 2)),
        ((2, 4), (2, 2)),
        ((4, 2), (1, 4)),
    ];
    let [along_m, _] = CUBE_STRIPS;
    for (steps, planes) in IN_PLACE_BOXES {
        for (pipelining, stage_steps) in [
            (Pipelining::DOUBLE, 2),
            (Pipelining::SINGLE, 2),
            (Pipelining::SINGLE, 4),
        ] {
            let mk = CubeStagedMatmulMicrokernelSettings::in_steps(steps, planes, pipelining)
                .staging(StagedOperands::Rhs)
                .stage_steps(stage_steps);
            push_unique(listed, on_grid(mk));
            if pipelining == Pipelining::DOUBLE && stage_steps == 2 && planes.0 * planes.1 >= 8 {
                push_unique(
                    listed,
                    CubeStagedRegionMatmulRoutineSettings::new(mk, 0, along_m),
                );
            }
        }
    }
}

fn stored_packed_settings(hw: &Hardware, listed: &mut Vec<CubeStagedRegionMatmulRoutineSettings>) {
    let decodes = CubeStagedMatmulRoutineSettings::decodes_in_registers(hw);
    if !decodes && !hw.unit_async_copy() {
        return;
    }
    let [along_m, _] = CUBE_STRIPS;
    for (fragments, planes) in [
        ((4, 2, 2), (2, 4)),
        ((4, 4, 2), (2, 2)),
        ((4, 2, 2), (2, 2)),
        ((2, 4, 2), (2, 2)),
        ((4, 2, 2), (1, 4)),
    ] {
        let double =
            CubeStagedMatmulRoutineSettings::stored_draining(fragments, planes, Pipelining::DOUBLE);
        push_unique(listed, on_grid(double));
        if planes.0 * planes.1 >= 8 {
            push_unique(
                listed,
                CubeStagedRegionMatmulRoutineSettings::new(double, 0, along_m),
            );
        }
        push_unique(
            listed,
            on_grid(CubeStagedMatmulRoutineSettings::stored_draining(
                fragments,
                planes,
                Pipelining::SINGLE,
            )),
        );
    }
    for mk in [
        CubeStagedMatmulRoutineSettings::STORED[0],
        CubeStagedMatmulRoutineSettings::STORED[1],
    ] {
        push_unique(listed, on_grid(mk));
    }
    if !decodes {
        return;
    }
    push_unique(
        listed,
        on_grid(CubeStagedMatmulRoutineSettings::STORED_WIDEST[0]),
    );
}

fn decoded_packed_settings(listed: &mut Vec<CubeStagedRegionMatmulRoutineSettings>) {
    const DECODED_BOXES: [((usize, usize), (usize, usize)); 11] = [
        ((4, 2), (2, 4)),
        ((4, 2), (2, 2)),
        ((2, 4), (2, 2)),
        ((4, 2), (1, 4)),
        ((4, 2), (1, 2)),
        ((2, 2), (1, 2)),
        ((1, 2), (1, 2)),
        ((1, 2), (1, 4)),
        ((1, 4), (1, 4)),
        ((2, 2), (1, 4)),
        ((2, 4), (1, 4)),
    ];
    for (steps, planes) in DECODED_BOXES {
        for pipelining in [Pipelining::DOUBLE, Pipelining::SINGLE] {
            push_unique(
                listed,
                on_grid(
                    CubeStagedMatmulMicrokernelSettings::in_steps(steps, planes, pipelining)
                        .stage_steps(2),
                ),
            );
        }
        if matches!(planes, (1, 4) | (2, 2)) {
            push_unique(
                listed,
                on_grid(
                    CubeStagedMatmulMicrokernelSettings::in_steps(
                        steps,
                        planes,
                        Pipelining::SINGLE,
                    )
                    .stage_steps(4),
                ),
            );
        }
    }
}

fn on_grid(
    microkernel: CubeStagedMatmulMicrokernelSettings,
) -> CubeStagedRegionMatmulRoutineSettings {
    CubeStagedRegionMatmulRoutineSettings::new(microkernel, 0, CubeOrder::RowMajor)
}

fn push_unique(
    listed: &mut Vec<CubeStagedRegionMatmulRoutineSettings>,
    setting: CubeStagedRegionMatmulRoutineSettings,
) {
    if !listed.contains(&setting) {
        listed.push(setting);
    }
}
