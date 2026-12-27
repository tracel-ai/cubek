//! Settings and listing for cube-scope shuffle matmul ([`CubeShuffleMatmulRoutineSettings`]).

use super::LoadingSchedule;
use core::num::NonZeroUsize;
use cubek_compose::settings::{
    CubeCompositionSettings, CubeShuffleStoreKind, CubeTiledContractSettings, ScopeSettings,
};
use cubek_microkernel::matmul::cube::CubeShuffleMatmulMicrokernelSettings;
use cubek_microkernel::matmul::plane::{
    PlaneFragmentDecoding, PlaneFragmentMatmulMicrokernel, PlaneFragmentRowsAlong,
};
use cubek_std::Hardware;
use cubek_std::microkernel::Microkernel;

/// Settings for cube-scope shuffle matmul.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeShuffleMatmulRoutineSettings {
    pub microkernel: CubeShuffleMatmulMicrokernelSettings,
    /// Cubes a compute unit the launch is capped at against a packed rhs, each cube walking a
    /// run of the boxes of columns rather than taking one: its lhs, the same from box to box, is
    /// read once a cube. A cube a box where `None`, and where the device does not say how many
    /// compute units it has.
    pub cubes_per_worker: Option<NonZeroUsize>,
}

impl CubeShuffleMatmulRoutineSettings {
    pub const DEFAULT: Self = Self {
        microkernel: CubeShuffleMatmulMicrokernelSettings::DEFAULT,
        cubes_per_worker: None,
    };

    /// The lead against a packed rhs: the software planes one read a step, four planes a cube.
    pub const PACKED: Self = Self {
        microkernel: CubeShuffleMatmulMicrokernelSettings::PACKED,
        cubes_per_worker: None,
    };

    /// Lists every float cube-shuffle configuration worth racing on `hw`.
    pub fn list(hw: &Hardware) -> Vec<Self> {
        cubek_microkernel::matmul::cube::CubeShuffleMatmulMicrokernel::settings(hw)
            .into_iter()
            .map(|microkernel| Self {
                microkernel,
                cubes_per_worker: None,
            })
            .collect()
    }

    /// Lists packed cube-shuffle settings used for region-handoff launches (such as gated SwiGLU).
    pub(crate) fn region_packed_list(hw: &Hardware) -> Vec<Self> {
        CubeShuffleMatmulMicrokernelSettings::packed(hw)
            .into_iter()
            .map(|microkernel| Self {
                microkernel,
                cubes_per_worker: None,
            })
            .chain(persistent_fragment_settings(hw))
            .chain(LoadingSchedule::MEASURED.map(LoadingSchedule::settings))
            .collect()
    }

    /// Lists every packed cube-shuffle configuration worth racing on `hw`.
    pub fn packed_list(hw: &Hardware) -> Vec<Self> {
        let mut listed = Self::region_packed_list(hw);
        for setting in extended_wave_quantized_settings(hw) {
            if !listed.contains(&setting) {
                listed.push(setting);
            }
        }
        listed
    }

    /// Converts these settings into the [`ScopeSettings`] accepted by `cubek-compose`.
    pub const fn scope_settings(self) -> ScopeSettings {
        ScopeSettings::Cube(CubeCompositionSettings {
            tiled_contract: Some(CubeTiledContractSettings::Shuffle {
                microkernel: self.microkernel,
                cubes_per_worker_count: self.cubes_per_worker,
                store: CubeShuffleStoreKind::Direct,
            }),
            ..CubeCompositionSettings::DEFAULT
        })
    }
}

impl core::fmt::Display for CubeShuffleMatmulRoutineSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "cube-shuffle-matmul {}", self.microkernel)?;
        match self.cubes_per_worker {
            Some(per) => write!(f, " cubes_per_worker={per}"),
            None => Ok(()),
        }
    }
}

fn persistent_fragment_settings(hw: &Hardware) -> Vec<CubeShuffleMatmulRoutineSettings> {
    if PlaneFragmentMatmulMicrokernel::decoding_on(hw) != PlaneFragmentDecoding::EachCodeOnce {
        return Vec::new();
    }
    use PlaneFragmentRowsAlong as Rows;
    let mut settings = Vec::new();
    for rows_along in [Rows::M, Rows::N] {
        for along_n in [1, 2] {
            for planes in [8, 16] {
                for per_worker in [2, 4] {
                    settings.push(CubeShuffleMatmulRoutineSettings {
                        microkernel: CubeShuffleMatmulMicrokernelSettings::fragments(
                            along_n, planes, rows_along,
                        ),
                        cubes_per_worker: Some(
                            NonZeroUsize::new(per_worker).expect("cubes per worker is non-zero"),
                        ),
                    });
                }
            }
        }
    }
    let multi_row_grids = [
        (2, 1, 8, 8, Rows::M),
        (2, 1, 8, 16, Rows::M),
        (2, 2, 8, 8, Rows::M),
        (2, 2, 8, 16, Rows::M),
        (2, 1, 4, 8, Rows::M),
        (2, 2, 4, 8, Rows::M),
        (2, 1, 8, 8, Rows::N),
        (4, 1, 8, 8, Rows::N),
        (4, 1, 4, 8, Rows::N),
    ];
    for (along_m, along_n, depth, planes, rows_along) in multi_row_grids {
        for per_worker in [2, 4] {
            settings.push(CubeShuffleMatmulRoutineSettings {
                microkernel: CubeShuffleMatmulMicrokernelSettings::fragments_grid(
                    along_m, along_n, depth, planes, rows_along,
                ),
                cubes_per_worker: Some(
                    NonZeroUsize::new(per_worker).expect("cubes per worker is non-zero"),
                ),
            });
        }
    }
    let wave_quantized = [
        (1, 1, 8, 5, 1),
        (1, 1, 8, 5, 2),
        (1, 1, 8, 5, 3),
        (1, 2, 8, 5, 1),
        (1, 2, 8, 5, 3),
        (1, 1, 8, 8, 1),
        (1, 1, 8, 8, 3),
        (1, 2, 8, 8, 1),
        (1, 2, 8, 8, 3),
        (1, 1, 8, 16, 1),
        (1, 1, 8, 16, 3),
        (2, 1, 8, 5, 1),
        (2, 1, 8, 5, 3),
        (2, 1, 8, 8, 1),
        (2, 1, 8, 8, 3),
        (2, 2, 8, 8, 1),
        (2, 2, 8, 8, 3),
    ];
    for (along_m, along_n, depth, planes, per_worker) in wave_quantized {
        settings.push(CubeShuffleMatmulRoutineSettings {
            microkernel: CubeShuffleMatmulMicrokernelSettings::fragments_grid(
                along_m,
                along_n,
                depth,
                planes,
                Rows::M,
            ),
            cubes_per_worker: Some(
                NonZeroUsize::new(per_worker).expect("cubes per worker is non-zero"),
            ),
        });
    }
    settings
}

fn extended_wave_quantized_settings(hw: &Hardware) -> Vec<CubeShuffleMatmulRoutineSettings> {
    if PlaneFragmentMatmulMicrokernel::decoding_on(hw) != PlaneFragmentDecoding::EachCodeOnce {
        return Vec::new();
    }
    use PlaneFragmentRowsAlong as Rows;
    let specs: &[(usize, usize, usize, usize, Option<usize>)] = &[
        (1, 1, 8, 10, None),
        (1, 2, 8, 10, None),
        (1, 4, 8, 5, None),
        (2, 2, 8, 5, None),
        (2, 4, 8, 5, None),
        (2, 2, 8, 5, Some(1)),
        (2, 2, 8, 5, Some(2)),
        (2, 2, 8, 5, Some(3)),
        (2, 2, 4, 5, Some(1)),
        (2, 2, 4, 5, Some(2)),
        (2, 4, 8, 4, Some(1)),
        (2, 4, 8, 4, Some(2)),
        (2, 4, 8, 5, Some(1)),
        (2, 4, 8, 5, Some(2)),
        (2, 4, 8, 5, Some(3)),
        (2, 4, 8, 8, Some(1)),
        (2, 4, 8, 8, Some(2)),
        (2, 4, 8, 8, Some(3)),
    ];
    specs
        .iter()
        .map(
            |&(along_m, along_n, depth, planes, per_worker)| CubeShuffleMatmulRoutineSettings {
                microkernel: CubeShuffleMatmulMicrokernelSettings::fragments_grid(
                    along_m,
                    along_n,
                    depth,
                    planes,
                    Rows::M,
                ),
                cubes_per_worker: per_worker
                    .map(|n| NonZeroUsize::new(n).expect("cubes per worker is non-zero")),
            },
        )
        .collect()
}
