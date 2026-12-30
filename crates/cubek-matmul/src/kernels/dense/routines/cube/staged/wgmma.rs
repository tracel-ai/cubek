//! Settings and listing for cube-scope staged plane-group MMA (`wgmma`) matmul
//! ([`CubeStagedWgmmaMatmulRoutineSettings`]).

use crate::kernels::CubeOrderLabel;
use cubecl::tile::space::{ComputeScope, CubeOrder};
use cubecl::tile::stage::Pipelining;
use cubek_compose::settings::{CubeCompositionSettings, CubeTiledContractSettings, ScopeSettings};
use cubek_microkernel::matmul::cube::{CubeStagedMatmulMicrokernelSettings, MatmulPlaneLayout};
use cubek_microkernel::matmul::plane::PlaneFragmentMatmulMicrokernelSettings;
use cubek_std::Hardware;

/// Settings for cube-scope staged matmul using plane-group MMA (`wgmma`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedWgmmaMatmulRoutineSettings {
    pub microkernel: CubeStagedMatmulMicrokernelSettings,
    pub cube_order: CubeOrder,
}

impl CubeStagedWgmmaMatmulRoutineSettings {
    /// Lists every `wgmma` configuration worth racing on `hw`.
    pub fn list(hw: &Hardware) -> Vec<Self> {
        if !hw.bulk_tensor_copy() || hw.properties.features.matmul.wgmma.iter().next().is_none() {
            return Vec::new();
        }
        vec![Self {
            microkernel: CubeStagedMatmulMicrokernelSettings::boxed(
                PlaneFragmentMatmulMicrokernelSettings::grid(1, 16, 4),
                MatmulPlaneLayout::new(2, 1),
            )
            .pipelined(Pipelining::DOUBLE)
            .held_by(ComputeScope::MMA_PLANE_GROUP),
            cube_order: CubeOrder::RowMajor,
        }]
    }

    /// Converts these settings into the [`ScopeSettings`] accepted by `cubek-compose`.
    pub const fn scope_settings(self) -> ScopeSettings {
        ScopeSettings::Cube(CubeCompositionSettings {
            tiled_contract: Some(CubeTiledContractSettings::StagedWgmma {
                microkernel: self.microkernel,
                cube_order: self.cube_order,
            }),
            ..CubeCompositionSettings::DEFAULT
        })
    }
}

impl core::fmt::Display for CubeStagedWgmmaMatmulRoutineSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "cube-staged-wgmma-matmul {}{}",
            self.microkernel,
            CubeOrderLabel(self.cube_order)
        )
    }
}
