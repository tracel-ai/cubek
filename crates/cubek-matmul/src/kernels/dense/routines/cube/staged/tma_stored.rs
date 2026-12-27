//! Settings and listing for cube-scope staged TMA-stored matmul
//! ([`CubeStagedTmaStoredMatmulRoutineSettings`]).

use super::block_scaled::{BlockScaledSettingProber, StagedShape};
use super::units::CubeStagedMatmulRoutineSettings;
use crate::kernels::{CUBE_STRIPS, CubeOrderLabel};
use cubecl::tile::space::CubeOrder;
use cubecl::tile::stage::Pipelining;
use cubek_compose::settings::{
    CubeCompositionSettings, CubeFillEngineKind, CubeTiledContractSettings, CubeTiledStoreKind,
    ScopeSettings,
};
use cubek_microkernel::matmul::cube::CubeStagedMatmulMicrokernelSettings;
use cubek_std::Hardware;

/// Settings for cube-scope staged matmul storing each output box via TMA.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedTmaStoredMatmulRoutineSettings {
    pub microkernel: CubeStagedMatmulMicrokernelSettings,
    /// Planes set aside to fill the stages, beside the ones that contract.
    pub filling_planes: usize,
    pub cube_order: CubeOrder,
}

impl CubeStagedTmaStoredMatmulRoutineSettings {
    /// Lists every float TMA-stored configuration worth racing on `hw`.
    pub fn list(hw: &Hardware) -> Vec<Self> {
        Self::whole_box_settings(hw, Self::new)
    }

    /// Lists every block-scaled TMA-stored configuration worth racing on `hw`.
    pub fn block_scaled_list(hw: &Hardware) -> Vec<Self> {
        if !hw.bulk_tensor_copy() {
            return Vec::new();
        }
        let scope_settings = |setting: &Self| setting.scope_settings();
        let mut listed = Self::block_scaled_whole_box_settings(hw, Self::new, scope_settings);
        for setting in block_scaled_extended_whole_box_settings(hw, Self::new, scope_settings) {
            if !listed.contains(&setting) {
                listed.push(setting);
            }
        }
        listed
    }

    /// Converts these settings into the [`ScopeSettings`] accepted by `cubek-compose`.
    pub const fn scope_settings(self) -> ScopeSettings {
        ScopeSettings::Cube(CubeCompositionSettings {
            tiled_contract: Some(CubeTiledContractSettings::Staged {
                microkernel: self.microkernel,
                fill_engine: CubeFillEngineKind::Tma,
                filling_planes_count: self.filling_planes,
                store: CubeTiledStoreKind::Tma,
                cube_order: self.cube_order,
            }),
            ..CubeCompositionSettings::DEFAULT
        })
    }
}

impl CubeStagedTmaStoredMatmulRoutineSettings {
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

    /// Float whole-box settings shared between TMA-stored and region-handoff launches.
    pub(crate) fn whole_box_settings<S>(
        hw: &Hardware,
        setting: impl Fn(CubeStagedMatmulMicrokernelSettings, usize, CubeOrder) -> S,
    ) -> Vec<S> {
        if !hw.bulk_tensor_copy() {
            return Vec::new();
        }
        [((2, 8, 4), (2, 2)), ((2, 4, 4), (2, 2))]
            .map(|(grid, planes)| {
                setting(
                    CubeStagedMatmulRoutineSettings::boxed_microkernel(grid, planes)
                        .pipelined(Pipelining::TRIPLE),
                    1,
                    CubeOrder::RowMajor,
                )
            })
            .into()
    }

    /// Core block-scaled whole-box settings shared between TMA-stored and region-handoff launches.
    pub(crate) fn block_scaled_whole_box_settings<S: PartialEq>(
        hw: &Hardware,
        setting: impl Fn(CubeStagedMatmulMicrokernelSettings, usize, CubeOrder) -> S,
        scope_settings: impl Fn(&S) -> ScopeSettings,
    ) -> Vec<S> {
        if !hw.bulk_tensor_copy() {
            return Vec::new();
        }
        let shape = |steps, planes| StagedShape {
            steps,
            planes,
            planes_along_k: 1,
            pipelining: Pipelining::TRIPLE,
        };
        let shapes = [
            shape((4, 4, 1), (2, 4)),
            shape((2, 4, 1), (4, 2)),
            shape((2, 4, 1), (2, 4)),
        ];
        let setting = &setting;
        let filled_by = |filling_planes: usize| {
            move |microkernel| setting(microkernel, filling_planes, CubeOrder::RowMajor)
        };
        let mut listed =
            BlockScaledSettingProber::probe_cube_staged(hw, &shapes, filled_by(0), &scope_settings);
        let deep = StagedShape {
            pipelining: Pipelining::QUAD,
            ..shapes[0]
        };
        listed.extend(BlockScaledSettingProber::probe_cube_staged(
            hw,
            &[deep],
            filled_by(2),
            &scope_settings,
        ));
        listed
    }
}

impl core::fmt::Display for CubeStagedTmaStoredMatmulRoutineSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "cube-staged-tma-stored-matmul {} filling_planes={}{}",
            self.microkernel,
            self.filling_planes,
            CubeOrderLabel(self.cube_order)
        )
    }
}

fn block_scaled_extended_whole_box_settings<S: PartialEq>(
    hw: &Hardware,
    setting: impl Fn(CubeStagedMatmulMicrokernelSettings, usize, CubeOrder) -> S,
    scope_settings: impl Fn(&S) -> ScopeSettings,
) -> Vec<S> {
    let shape = |steps, planes, pipelining| StagedShape {
        steps,
        planes,
        planes_along_k: 1,
        pipelining,
    };
    let (double, triple, quad) = (Pipelining::DOUBLE, Pipelining::TRIPLE, Pipelining::QUAD);
    let no_filler_shapes = [
        shape((2, 1, 1), (1, 4), quad),
        shape((2, 2, 1), (1, 4), quad),
        shape((1, 2, 1), (2, 4), quad),
        shape((2, 4, 1), (1, 4), triple),
        shape((2, 4, 1), (1, 4), quad),
        shape((1, 4, 1), (2, 4), triple),
        shape((1, 4, 1), (2, 4), quad),
        shape((2, 1, 1), (2, 4), quad),
        shape((2, 2, 1), (2, 2), quad),
        shape((2, 2, 1), (2, 4), triple),
        shape((2, 2, 1), (2, 4), quad),
        shape((2, 4, 1), (2, 2), quad),
        shape((2, 8, 1), (2, 2), double),
    ];
    let two_filler_shapes = [
        shape((2, 1, 1), (1, 4), quad),
        shape((2, 2, 1), (1, 4), quad),
        shape((1, 2, 1), (2, 4), quad),
        shape((2, 4, 1), (1, 4), triple),
        shape((2, 4, 1), (1, 4), quad),
        shape((1, 4, 1), (2, 4), triple),
        shape((1, 4, 1), (2, 4), quad),
        shape((2, 1, 1), (2, 4), quad),
        shape((2, 2, 1), (2, 2), quad),
        shape((2, 2, 1), (2, 4), triple),
        shape((2, 2, 1), (2, 4), quad),
        shape((2, 4, 1), (2, 2), quad),
        shape((2, 4, 1), (2, 4), triple),
        shape((2, 4, 1), (2, 4), quad),
        shape((2, 8, 1), (2, 2), triple),
        shape((2, 8, 1), (2, 2), quad),
        shape((2, 4, 1), (4, 2), triple),
        shape((2, 4, 1), (4, 2), quad),
        shape((4, 2, 1), (2, 4), triple),
        shape((4, 2, 1), (2, 4), quad),
        shape((2, 8, 1), (4, 2), quad),
    ];
    let strip_shapes = [
        shape((4, 4, 1), (2, 4), quad),
        shape((2, 4, 1), (4, 2), triple),
        shape((2, 4, 1), (4, 2), quad),
        shape((2, 4, 1), (2, 4), quad),
    ];
    let groups: [(&[StagedShape], usize, CubeOrder); 4] = [
        (&no_filler_shapes, 0, CubeOrder::RowMajor),
        (&two_filler_shapes, 2, CubeOrder::RowMajor),
        (&strip_shapes, 2, CUBE_STRIPS[0]),
        (&strip_shapes, 2, CUBE_STRIPS[1]),
    ];
    let mut listed = Vec::new();
    for (shapes, filling_planes, cube_order) in groups {
        for candidate in BlockScaledSettingProber::probe_cube_staged(
            hw,
            shapes,
            |microkernel| setting(microkernel, filling_planes, cube_order),
            &scope_settings,
        ) {
            if !listed.contains(&candidate) {
                listed.push(candidate);
            }
        }
    }
    listed
}
