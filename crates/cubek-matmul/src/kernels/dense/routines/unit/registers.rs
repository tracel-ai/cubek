//! Settings and listing for unit-scope register-blocked matmul
//! ([`UnitRegistersMatmulRoutineSettings`]).

use crate::kernels::{CUBE_STRIPS, CubeOrderLabel};
use core::num::NonZeroUsize;
use cubecl::tile::space::CubeOrder;
use cubek_compose::settings::{ScopeSettings, UnitCompositionSettings, UnitContractSettings};
use cubek_microkernel::matmul::cube::MatmulPlaneLayout;
use cubek_microkernel::matmul::unit::{
    UnitRegistersMatmulMicrokernel, UnitRegistersMatmulMicrokernelSettings,
};
use cubek_std::Hardware;
use cubek_std::microkernel::Microkernel;
use cubek_std::selector::divisor_at_most;

/// Settings for unit-scope register-blocked matmul.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UnitRegistersMatmulRoutineSettings {
    pub microkernel: UnitRegistersMatmulMicrokernelSettings,
    /// How the planes one cube groups are laid out over the output.
    pub planes: MatmulPlaneLayout,
    /// Blocks along `n` one plane's units take in turns, however many units the plane has.
    pub blocks_per_plane: NonZeroUsize,
    /// The order the cubes take their blocks of planes in.
    pub cube_order: CubeOrder,
}

impl UnitRegistersMatmulRoutineSettings {
    pub const DEFAULT: Self = Self {
        microkernel: UnitRegistersMatmulMicrokernelSettings::DEFAULT,
        planes: MatmulPlaneLayout::new(4, 1),
        blocks_per_plane: NonZeroUsize::new(32).unwrap(),
        cube_order: CubeOrder::RowMajor,
    };

    /// Lists every unit-registers configuration worth racing on `hw`.
    pub fn list(hw: &Hardware) -> Vec<Self> {
        let lead = Self::DEFAULT;
        let blocks = UnitRegistersMatmulMicrokernel::settings(hw)
            .into_iter()
            .map(|microkernel| Self {
                microkernel,
                ..lead
            });
        let planes =
            [(2, 1), (8, 1), (2, 2), (hw.full_cube_planes(), 1)].map(|(rows, columns)| Self {
                planes: MatmulPlaneLayout::new(rows, columns),
                ..lead
            });
        let shares = [16, 64].map(|blocks| Self {
            blocks_per_plane: NonZeroUsize::new(blocks).unwrap(),
            ..lead
        });
        let cube_orders = CUBE_STRIPS.map(|cube_order| Self { cube_order, ..lead });
        blocks
            .chain(planes)
            .chain(shares)
            .chain(cube_orders)
            .collect()
    }

    /// Converts these settings into the [`ScopeSettings`] accepted by `cubek-compose`.
    pub const fn scope_settings(self) -> ScopeSettings {
        ScopeSettings::Unit(UnitCompositionSettings {
            contract: Some(UnitContractSettings::Registers {
                microkernel: self.microkernel,
                planes: self.planes,
                blocks_per_plane_count: self.blocks_per_plane,
                cube_order: self.cube_order,
            }),
            ..UnitCompositionSettings::DEFAULT
        })
    }

    /// Blocks along `n` per plane. A one-unit plane (CPU runtime) takes the largest divisor of
    /// `n / columns` up to the setting, so no plane's row overhangs `n` and masks its accesses.
    /// Wider planes keep the setting, since fewer blocks would idle their units, as does an `n`
    /// that `columns` does not divide.
    pub fn fitted_blocks_per_plane(&self, n: usize, plane_width: u32) -> usize {
        let columns = self.microkernel.columns.get();
        let setting = self.blocks_per_plane.get();
        match plane_width == 1 && n.is_multiple_of(columns) {
            true => divisor_at_most(n / columns, setting),
            false => setting,
        }
    }

    /// Settings for a CPU runtime, where a plane is one unit on one core. Tuned for a col rhs.
    ///
    /// - Planes: one per core, all along `m`. [`DEFAULT`](Self::DEFAULT) uses 4.
    /// - Block: `3x2`, depth 8. A col rhs is read in `depth`-wide lines along `K` and each cell
    ///   holds one line of partials, so a cell costs `depth` registers. 8 divides the `K` of
    ///   common 1x1 convolutions (24, 56); 16 does not.
    /// - Cubes: strips of 4 along `m`, so the lhs rows of a strip stay in cache across `n`.
    pub fn cpu_col_rhs(hw: &Hardware) -> Self {
        Self {
            microkernel: UnitRegistersMatmulMicrokernelSettings {
                rows: NonZeroUsize::new(3).unwrap(),
                columns: NonZeroUsize::new(2).unwrap(),
                depth: NonZeroUsize::new(8).unwrap(),
            },
            planes: MatmulPlaneLayout::new(hw.full_cube_planes(), 1),
            blocks_per_plane: Self::DEFAULT.blocks_per_plane,
            cube_order: CUBE_STRIPS[0],
        }
    }
}

impl core::fmt::Display for UnitRegistersMatmulRoutineSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "unit-registers-matmul {} {} blocks_per_plane={}{}",
            self.microkernel,
            self.planes,
            self.blocks_per_plane,
            CubeOrderLabel(self.cube_order)
        )
    }
}
