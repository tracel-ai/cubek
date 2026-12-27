//! Settings and listing for cube-scope staged TMA filler matmul
//! ([`CubeStagedFillerMatmulRoutineSettings`]).

use crate::kernels::CubeOrderLabel;
use core::num::NonZeroUsize;
use cubecl::tile::space::CubeOrder;
use cubecl::tile::stage::Pipelining;
use cubek_compose::settings::{
    CubeCompositionSettings, CubeFillEngineKind, CubeTiledContractSettings, CubeTiledStoreKind,
    ScopeSettings,
};
use cubek_microkernel::matmul::cube::{CubeStagedMatmulMicrokernelSettings, MatmulPlaneLayout};
use cubek_microkernel::matmul::plane::{
    PlaneFragmentMatmulMicrokernelSettings, PlaneFragmentRowsAlong,
};
use cubek_std::Hardware;

/// Settings for cube-scope staged matmul with dedicated TMA filling planes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedFillerMatmulRoutineSettings {
    pub microkernel: CubeStagedMatmulMicrokernelSettings,
    /// Planes set aside to fill the stages, beside the ones that contract.
    pub filling_planes: NonZeroUsize,
    pub cube_order: CubeOrder,
}

impl CubeStagedFillerMatmulRoutineSettings {
    const STORED: [CubeStagedMatmulMicrokernelSettings; 3] = [
        CubeStagedMatmulMicrokernelSettings::stored((4, 2, 4), (2, 2), Pipelining::TRIPLE)
            .rows_along(PlaneFragmentRowsAlong::N),
        CubeStagedMatmulMicrokernelSettings::stored((8, 2, 4), (2, 4), Pipelining::TRIPLE)
            .rows_along(PlaneFragmentRowsAlong::N),
        CubeStagedMatmulMicrokernelSettings::stored((8, 1, 4), (1, 8), Pipelining::TRIPLE)
            .rows_along(PlaneFragmentRowsAlong::N),
    ];

    /// Lists every float TMA-filler configuration worth racing on `hw`.
    pub fn list(hw: &Hardware) -> Vec<Self> {
        if !hw.bulk_tensor_copy() {
            return Vec::new();
        }
        let boxed = |(along_m, along_n, depth), (planes_m, planes_n)| {
            CubeStagedMatmulMicrokernelSettings::boxed(
                PlaneFragmentMatmulMicrokernelSettings::grid(along_m, along_n, depth),
                MatmulPlaneLayout::new(planes_m, planes_n),
            )
        };
        [
            ((2, 8, 2), (2, 2), Pipelining::DOUBLE),
            ((4, 4, 4), (2, 4), Pipelining::TRIPLE),
        ]
        .map(|(grid, planes, ring)| Self {
            microkernel: boxed(grid, planes).pipelined(ring),
            filling_planes: NonZeroUsize::MIN,
            cube_order: CubeOrder::RowMajor,
        })
        .into()
    }

    /// Lists every packed TMA-filler configuration worth racing on `hw`.
    pub fn packed_list(hw: &Hardware) -> Vec<Self> {
        if !hw.bulk_tensor_copy() {
            return Vec::new();
        }
        Self::STORED
            .into_iter()
            .map(|microkernel| Self {
                microkernel,
                filling_planes: NonZeroUsize::MIN,
                cube_order: CubeOrder::RowMajor,
            })
            .collect()
    }

    /// Converts these settings into the [`ScopeSettings`] accepted by `cubek-compose`.
    pub const fn scope_settings(self) -> ScopeSettings {
        ScopeSettings::Cube(CubeCompositionSettings {
            tiled_contract: Some(CubeTiledContractSettings::Staged {
                microkernel: self.microkernel,
                fill_engine: CubeFillEngineKind::Tma,
                filling_planes_count: self.filling_planes.get(),
                store: CubeTiledStoreKind::Fragments,
                cube_order: self.cube_order,
            }),
            ..CubeCompositionSettings::DEFAULT
        })
    }
}

impl core::fmt::Display for CubeStagedFillerMatmulRoutineSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "cube-staged-tma-filler-matmul {} filling_planes={}{}",
            self.microkernel,
            self.filling_planes,
            CubeOrderLabel(self.cube_order)
        )
    }
}
