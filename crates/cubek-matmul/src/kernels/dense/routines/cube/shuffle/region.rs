//! Settings and listing for region-handoff cube-shuffle matmul
//! ([`CubeShuffleRegionMatmulRoutineSettings`]).

use super::CubeShuffleMatmulRoutineSettings;
use core::num::NonZeroUsize;
use cubek_compose::settings::{
    CubeCompositionSettings, CubeShuffleStoreKind, CubeTiledContractSettings, ScopeSettings,
};
use cubek_microkernel::matmul::cube::CubeShuffleMatmulMicrokernelSettings;
use cubek_std::Hardware;

/// Settings for region-handoff cube-shuffle matmul.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeShuffleRegionMatmulRoutineSettings {
    pub microkernel: CubeShuffleMatmulMicrokernelSettings,
    /// Cubes a compute unit the launch is capped at, each cube walking a run of boxes of columns;
    /// one cube a box where `None`.
    pub cubes_per_worker: Option<NonZeroUsize>,
}

impl CubeShuffleRegionMatmulRoutineSettings {
    /// Lists every region-handoff cube-shuffle configuration worth racing on `hw`.
    pub fn list(hw: &Hardware) -> Vec<Self> {
        if hw.plane_size().is_err() {
            return Vec::new();
        }
        CubeShuffleMatmulRoutineSettings::region_packed_list(hw)
            .into_iter()
            .map(Self::from)
            .collect()
    }

    /// Converts these settings into the [`ScopeSettings`] accepted by `cubek-compose`.
    pub const fn scope_settings(self) -> ScopeSettings {
        ScopeSettings::Cube(CubeCompositionSettings {
            tiled_contract: Some(CubeTiledContractSettings::Shuffle {
                microkernel: self.microkernel,
                cubes_per_worker_count: self.cubes_per_worker,
                store: CubeShuffleStoreKind::Region,
            }),
            ..CubeCompositionSettings::DEFAULT
        })
    }
}

impl From<CubeShuffleMatmulRoutineSettings> for CubeShuffleRegionMatmulRoutineSettings {
    fn from(settings: CubeShuffleMatmulRoutineSettings) -> Self {
        Self {
            microkernel: settings.microkernel,
            cubes_per_worker: settings.cubes_per_worker,
        }
    }
}

impl core::fmt::Display for CubeShuffleRegionMatmulRoutineSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "cube-shuffle-region-matmul {}", self.microkernel)?;
        match self.cubes_per_worker {
            Some(per) => write!(f, " cubes_per_worker={per}"),
            None => Ok(()),
        }
    }
}
