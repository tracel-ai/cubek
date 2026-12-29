use cubek_compose::settings::{CubeCompositionSettings, CubeTiledContractSettings, ScopeSettings};
use cubek_microkernel::matmul::cube::{
    CubeStagedRegistersMatmulMicrokernel, CubeStagedRegistersMatmulMicrokernelSettings,
};
use cubek_std::Hardware;
use cubek_std::microkernel::Microkernel;

/// Settings for cube-scope staged matmul contracting in each unit's registers: what
/// [`CubeStagedMatmulRoutineSettings`](crate::kernels::CubeStagedMatmulRoutineSettings) is to a
/// device with a matrix instruction, for one without.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedRegistersMatmulRoutineSettings {
    pub microkernel: CubeStagedRegistersMatmulMicrokernelSettings,
}

impl CubeStagedRegistersMatmulRoutineSettings {
    pub const DEFAULT: Self = Self {
        microkernel: CubeStagedRegistersMatmulMicrokernelSettings::DEFAULT,
    };

    /// Lists every configuration worth racing on `hw`, against float inputs and packed ones alike:
    /// its stages hold the same decoded values.
    pub fn list(hw: &Hardware) -> Vec<Self> {
        CubeStagedRegistersMatmulMicrokernel::settings(hw)
            .into_iter()
            .map(|microkernel| Self { microkernel })
            .collect()
    }

    /// Converts these settings into the [`ScopeSettings`] accepted by `cubek-compose`.
    pub const fn scope_settings(self) -> ScopeSettings {
        ScopeSettings::Cube(CubeCompositionSettings {
            tiled_contract: Some(CubeTiledContractSettings::StagedRegisters {
                microkernel: self.microkernel,
            }),
            ..CubeCompositionSettings::DEFAULT
        })
    }
}

impl core::fmt::Display for CubeStagedRegistersMatmulRoutineSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "cube-staged-registers-matmul {}", self.microkernel)
    }
}
