use cubek_compose::settings::{CubeCompositionSettings, CubeTiledContractSettings, ScopeSettings};
use cubek_microkernel::matmul::cube::{
    CubeStagedIntegerMatmulMicrokernel, CubeStagedIntegerMatmulMicrokernelSettings,
};
use cubek_std::Hardware;
use cubek_std::microkernel::Microkernel;

/// Settings for cube-scope staged matmul of two inputs packed in 8-bit integers: what
/// [`CubeStagedRegistersMatmulRoutineSettings`](crate::kernels::CubeStagedRegistersMatmulRoutineSettings)
/// is to a product of floats. It reads both inputs as they are stored and quantizes neither.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedIntegerMatmulRoutineSettings {
    pub microkernel: CubeStagedIntegerMatmulMicrokernelSettings,
}

impl CubeStagedIntegerMatmulRoutineSettings {
    pub const DEFAULT: Self = Self {
        microkernel: CubeStagedIntegerMatmulMicrokernelSettings::DEFAULT,
    };

    /// Lists every configuration worth racing on `hw` against packed inputs, the only ones it serves.
    pub fn packed_list(hw: &Hardware) -> Vec<Self> {
        CubeStagedIntegerMatmulMicrokernel::settings(hw)
            .into_iter()
            .map(|microkernel| Self { microkernel })
            .collect()
    }

    /// Converts these settings into the [`ScopeSettings`] accepted by `cubek-compose`.
    pub const fn scope_settings(self) -> ScopeSettings {
        ScopeSettings::Cube(CubeCompositionSettings {
            tiled_contract: Some(CubeTiledContractSettings::StagedInteger {
                microkernel: self.microkernel,
            }),
            ..CubeCompositionSettings::DEFAULT
        })
    }
}

impl core::fmt::Display for CubeStagedIntegerMatmulRoutineSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "cube-staged-integer-matmul {}", self.microkernel)
    }
}
