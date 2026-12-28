//! Unit-scope composition settings ([`UnitCompositionSettings`], [`UnitContractSettings`]).

use core::num::NonZeroUsize;

use cubecl::tile::space::CubeOrder;
use cubek_microkernel::map::TranscendentalForm;
use cubek_microkernel::matmul::cube::MatmulPlaneLayout;
use cubek_microkernel::matmul::unit::UnitRegistersMatmulMicrokernelSettings;
use cubek_std::Hardware;

use super::dual_contract::{UnitDualContractGradSettings, UnitDualContractSettings};

/// Tunable knobs for a unit-scope tiled contraction launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UnitContractSettings {
    /// Register-tiled unit contraction where each unit owns a `(rows × cols)` output block.
    Registers {
        /// Per-unit register block and step depth.
        microkernel: UnitRegistersMatmulMicrokernelSettings,
        /// Layout of planes along output rows and columns within each cube.
        planes: MatmulPlaneLayout,
        /// Blocks along the output columns that each plane's units take in turns.
        blocks_per_plane_count: NonZeroUsize,
        /// Order in which cubes traverse output boxes.
        cube_order: CubeOrder,
    },
    /// Whole-K unit contraction where each unit owns every row of a column run and walks all
    /// of `K` alone.
    WholeK {
        /// Output columns one unit reads per step, counted in rhs reads.
        block_col_count: NonZeroUsize,
        /// Reduction steps one unit reads per step, counted in rhs reads.
        block_depth_count: NonZeroUsize,
        /// Planes grouped side by side along output columns in each cube.
        plane_count: NonZeroUsize,
        /// Blocks along the output columns that each plane's units take in turns.
        blocks_per_plane_count: NonZeroUsize,
    },
}

/// Tunable knobs for a unit-scope composition launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UnitCompositionSettings {
    /// Number of units spawned per cube.
    pub units_per_cube_count: u32,
    /// Target pseudorandom draws per unit in a unit-scope generator launch; uses the default when
    /// `None`.
    pub draws_per_unit_count: Option<NonZeroUsize>,
    /// Transcendental evaluation form for Box-Muller draws; uses hardware preference when `None`.
    pub transcendental_form: Option<TranscendentalForm>,
    /// Tiled contraction knobs for unit-scope contractions, when applicable.
    pub contract: Option<UnitContractSettings>,
    /// Dual-contraction knobs for unit-scope forward dual contractions, when applicable.
    pub dual_contract: Option<UnitDualContractSettings>,
    /// Dual-contraction-gradient knobs for unit-scope adjoint walks, when applicable.
    pub dual_contract_grad: Option<UnitDualContractGradSettings>,
}

impl UnitCompositionSettings {
    /// Baseline unit-scope configuration with 128 units per cube.
    pub const DEFAULT: Self = Self {
        units_per_cube_count: 128,
        draws_per_unit_count: None,
        transcendental_form: None,
        contract: None,
        dual_contract: None,
        dual_contract_grad: None,
    };

    /// Returns the dispatch plane width on `hw` clamped to cube unit and x-dimension limits (at
    /// least 1).
    pub fn clamped_dispatch_plane(hw: &Hardware) -> u32 {
        let limits = &hw.properties.hardware;
        hw.dispatch_plane_size()
            .min(limits.max_units_per_cube)
            .min(limits.max_cube_dim.0)
            .max(1)
    }
}

impl Default for UnitCompositionSettings {
    fn default() -> Self {
        Self::DEFAULT
    }
}
