//! Plane-scope composition settings ([`PlaneCompositionSettings`], [`PlaneContractSettings`]).

use core::num::NonZeroUsize;

use cubecl::tile::space::CubeOrder;
use cubek_microkernel::map::TranscendentalForm;
use cubek_microkernel::matmul::cube::MatmulPlaneLayout;

/// Tunable knobs for a plane-scope windowed contraction launch (such as direct tiled convolution).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneContractSettings {
    /// Whether each unit accumulates a single cell instead of the hardware's largest register
    /// block.
    pub one_cell_block: bool,
    /// Layout of planes along output rows and columns within each cube.
    pub planes: MatmulPlaneLayout,
    /// Blocks along the output columns that each plane's units iterate over.
    pub blocks_per_plane_count: NonZeroUsize,
    /// Order in which cubes traverse output boxes.
    pub cube_order: CubeOrder,
}

/// Tunable knobs for a plane-scope composition launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneCompositionSettings {
    /// Number of planes spawned per cube.
    pub planes_per_cube_count: u32,
    /// Target draw steps walked per plane in a plane-scope generator launch; uses the default when
    /// `None`.
    pub steps_per_plane_count: Option<NonZeroUsize>,
    /// Transcendental evaluation form for Box-Muller draws; uses hardware preference when `None`.
    pub transcendental_form: Option<TranscendentalForm>,
    /// Contraction layout settings for plane-window contractions, when applicable.
    pub contract: Option<PlaneContractSettings>,
}

impl PlaneCompositionSettings {
    /// Baseline plane-scope configuration with four planes per cube.
    pub const DEFAULT: Self = Self {
        planes_per_cube_count: 4,
        steps_per_plane_count: None,
        transcendental_form: None,
        contract: None,
    };
}

impl Default for PlaneCompositionSettings {
    fn default() -> Self {
        Self::DEFAULT
    }
}
