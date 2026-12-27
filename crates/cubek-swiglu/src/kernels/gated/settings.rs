//! Schedule settings for fused gated-product launches ([`GatedRoutineSettings`]).

use core::fmt::{Display, Formatter};
use core::num::NonZeroUsize;

use cubecl::tile::space::CubeOrder;
use cubek_compose::settings::{
    CubeCompositionSettings, CubeFillEngineKind, CubeShuffleStoreKind, CubeTiledContractSettings,
    CubeTiledStoreKind, ScopeSettings,
};
use cubek_matmul::kernels::{CubeOrderLabel, CubeShuffleRegionMatmulRoutine, MatmulRegion};
use cubek_microkernel::matmul::cube::{
    CubeShuffleMatmulMicrokernelSettings, CubeStagedMatmulMicrokernelSettings,
};
use cubek_std::Hardware;
use cubek_std::routine::Routine;

/// Schedule setting for a fused gated-product launch (`silu(lhs · gate) ⊙ (lhs · up)`),
/// selecting either a cube-staged or cube-shuffle contraction draining its cube box into a fused
/// region epilogue.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GatedRoutineSettings {
    /// Cube-scope staged contraction draining each cube's whole box into shared memory.
    Staged {
        /// Underlying cube-staged matmul microkernel knobs.
        microkernel: CubeStagedMatmulMicrokernelSettings,
        /// Dedicated planes set aside to fill stages (`0` when compute planes fill their own).
        filling_planes_count: usize,
        /// Order in which cubes traverse output boxes.
        cube_order: CubeOrder,
    },
    /// Cube-scope shuffle contraction splitting `K` across a cube's planes over a packed weight.
    Shuffle {
        /// Underlying cube-shuffle matmul microkernel knobs.
        microkernel: CubeShuffleMatmulMicrokernelSettings,
        /// Optional cap on launched cubes per hardware worker (persistent column walk).
        cubes_per_worker_count: Option<NonZeroUsize>,
    },
}

impl GatedRoutineSettings {
    /// Constructs a cube-staged gated-product setting.
    pub const fn staged(
        microkernel: CubeStagedMatmulMicrokernelSettings,
        filling_planes_count: usize,
        cube_order: CubeOrder,
    ) -> Self {
        Self::Staged {
            microkernel,
            filling_planes_count,
            cube_order,
        }
    }

    /// Constructs a cube-shuffle gated-product setting.
    pub const fn shuffle(
        microkernel: CubeShuffleMatmulMicrokernelSettings,
        cubes_per_worker_count: Option<NonZeroUsize>,
    ) -> Self {
        Self::Shuffle {
            microkernel,
            cubes_per_worker_count,
        }
    }

    /// Converts this schedule setting into the canonical `cubek-compose` [`ScopeSettings`].
    pub fn scope_settings(self) -> ScopeSettings {
        let tiled_contract = match self {
            Self::Staged {
                microkernel,
                filling_planes_count,
                cube_order,
            } => CubeTiledContractSettings::Staged {
                microkernel,
                fill_engine: CubeFillEngineKind::Auto,
                filling_planes_count,
                store: CubeTiledStoreKind::Region,
                cube_order,
            },
            Self::Shuffle {
                microkernel,
                cubes_per_worker_count,
            } => CubeTiledContractSettings::Shuffle {
                microkernel,
                cubes_per_worker_count,
                store: CubeShuffleStoreKind::Region,
            },
        };
        ScopeSettings::Cube(CubeCompositionSettings {
            tiled_contract: Some(tiled_contract),
            ..CubeCompositionSettings::DEFAULT
        })
    }

    /// Lists all cube-staged gated-product schedule settings worth racing on `hw`.
    pub fn staged_list(hw: &Hardware) -> Vec<Self> {
        MatmulRegion::settings(hw)
            .into_iter()
            .map(|s| Self::Staged {
                microkernel: s.microkernel,
                filling_planes_count: s.filling_planes,
                cube_order: s.cube_order,
            })
            .collect()
    }

    /// Lists all cube-shuffle gated-product schedule settings worth racing on `hw`.
    pub fn shuffle_list(hw: &Hardware) -> Vec<Self> {
        CubeShuffleRegionMatmulRoutine::settings(hw)
            .into_iter()
            .map(|s| Self::Shuffle {
                microkernel: s.microkernel,
                cubes_per_worker_count: s.cubes_per_worker,
            })
            .collect()
    }

    /// Lists all gated-product schedule settings (staged followed by shuffle) worth racing on `hw`.
    pub fn list(hw: &Hardware) -> Vec<Self> {
        let mut listed = Self::staged_list(hw);
        listed.extend(Self::shuffle_list(hw));
        listed
    }
}

impl Display for GatedRoutineSettings {
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        match *self {
            Self::Staged {
                microkernel,
                filling_planes_count,
                cube_order,
            } => write!(
                f,
                "cube-staged-gated-product {microkernel} filling_planes={filling_planes_count}{}",
                CubeOrderLabel(cube_order)
            ),
            Self::Shuffle {
                microkernel,
                cubes_per_worker_count,
            } => {
                write!(f, "cube-shuffle-gated-product {microkernel}")?;
                match cubes_per_worker_count {
                    Some(per) => write!(f, " cubes_per_worker={per}"),
                    None => Ok(()),
                }
            }
        }
    }
}
