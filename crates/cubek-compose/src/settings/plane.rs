//! Plane-scope composition settings ([`PlaneCompositionSettings`], [`PlaneStageSettings`],
//! [`PlaneContractSettings`], [`PlaneShuffleContractSettings`], [`PlaneTileCastSettings`],
//! [`OnlineSoftmaxMergeSettings`], [`RowDotSettings`], [`PlaneCopyCastSettings`]).

use core::num::NonZeroUsize;

use cubecl::tile::space::CubeOrder;
use cubek_microkernel::map::TranscendentalForm;
use cubek_microkernel::map::plane::PlaneCopyCastMicrokernelSettings;
use cubek_microkernel::matmul::cube::MatmulPlaneLayout;
use cubek_microkernel::matmul::plane::PlaneShuffleMatmulMicrokernelSettings;
use cubek_microkernel::row_reduce::plane::dot::PlaneRowDotMicrokernelSettings;

use super::dual_contract::PlaneDualContractGradSettings;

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

/// Tunable knobs for a plane-scope shuffle contraction launch (whole-row contraction reducing
/// across each plane via shuffles).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneShuffleContractSettings {
    /// Underlying plane-shuffle microkernel knobs (step width, columns per unit, block mode).
    pub microkernel: PlaneShuffleMatmulMicrokernelSettings,
    /// Planes per cube laid side by side along output columns.
    pub plane_count: NonZeroUsize,
    /// Optional cap on launched planes per hardware compute unit (persistent column walk).
    pub planes_per_worker_count: Option<NonZeroUsize>,
}

/// Tunable knobs for a plane-scope packed-matrix tile cast (dequantization) launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneTileCastSettings {
    /// Underlying plane-shuffle microkernel geometry driving packed tile placement.
    pub microkernel: PlaneShuffleMatmulMicrokernelSettings,
    /// Planes per cube laid side by side along output columns.
    pub plane_count: NonZeroUsize,
}

/// Tunable knobs for a plane-scope online-softmax partial-state merge launch.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct OnlineSoftmaxMergeSettings {
    /// Preferred vector width (in sum scalars) for reading partial-output slots; derives the
    /// widest power of two dividing the feature extent when `None`.
    pub slot_width_count: Option<NonZeroUsize>,
}

impl OnlineSoftmaxMergeSettings {
    /// Default online-softmax merge configuration using the widest admissible slot vector width.
    pub const DEFAULT: Self = Self {
        slot_width_count: None,
    };
}

/// Tunable knobs for a plane-scope unit-per-row dot-product reduction launch.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct RowDotSettings {
    /// Underlying plane row-dot microkernel knobs.
    pub microkernel: PlaneRowDotMicrokernelSettings,
}

impl RowDotSettings {
    /// Default plane row-dot configuration.
    pub const DEFAULT: Self = Self {
        microkernel: PlaneRowDotMicrokernelSettings::DEFAULT,
    };
}

/// Tunable knobs for a plane-scope 1- or 2-buffer floating-point tile copy-cast launch.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct PlaneCopyCastSettings {
    /// Underlying plane copy-cast microkernel knobs (rows per plane).
    pub microkernel: PlaneCopyCastMicrokernelSettings,
}

impl PlaneCopyCastSettings {
    /// Default plane copy-cast configuration (16 rows per plane).
    pub const DEFAULT: Self = Self {
        microkernel: PlaneCopyCastMicrokernelSettings::DEFAULT,
    };
}

/// Mutually exclusive stage-specific sub-settings for a plane-scope composition launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PlaneStageSettings {
    /// Contraction layout settings for plane-window contractions (such as direct tiled
    /// convolution).
    Contract(PlaneContractSettings),
    /// Contraction layout settings for plane-shuffle contractions.
    ShuffleContract(PlaneShuffleContractSettings),
    /// Placement settings for plane-scope packed tile casts (dequantization).
    TileCast(PlaneTileCastSettings),
    /// Dual-contraction-gradient knobs for plane-scope fragment adjoint walks.
    DualContractGrad(PlaneDualContractGradSettings),
    /// Online-softmax merge knobs for plane-scope split-state merges.
    OnlineSoftmaxMerge(OnlineSoftmaxMergeSettings),
    /// Row dot-product knobs for plane-scope unit-per-row dot reductions.
    RowDot(RowDotSettings),
    /// Copy-cast knobs for plane-scope 1- or 2-buffer floating-point tile casts.
    CopyCast(PlaneCopyCastSettings),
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
    /// Stage-specific sub-settings for specialized plane-scope launches, when applicable.
    pub stage: Option<PlaneStageSettings>,
}

impl PlaneCompositionSettings {
    /// Baseline plane-scope configuration with four planes per cube.
    pub const DEFAULT: Self = Self {
        planes_per_cube_count: 4,
        steps_per_plane_count: None,
        transcendental_form: None,
        stage: None,
    };

    /// Returns plane-window contraction settings when selected.
    pub const fn contract(&self) -> Option<PlaneContractSettings> {
        match self.stage {
            Some(PlaneStageSettings::Contract(s)) => Some(s),
            _ => None,
        }
    }

    /// Returns plane dual-contraction-gradient settings when selected.
    pub const fn dual_contract_grad(&self) -> Option<PlaneDualContractGradSettings> {
        match self.stage {
            Some(PlaneStageSettings::DualContractGrad(s)) => Some(s),
            _ => None,
        }
    }

    /// Returns plane online-softmax merge settings when selected.
    pub const fn online_softmax_merge(&self) -> Option<OnlineSoftmaxMergeSettings> {
        match self.stage {
            Some(PlaneStageSettings::OnlineSoftmaxMerge(s)) => Some(s),
            _ => None,
        }
    }

    /// Returns plane row-dot settings when selected.
    pub const fn row_dot(&self) -> Option<RowDotSettings> {
        match self.stage {
            Some(PlaneStageSettings::RowDot(s)) => Some(s),
            _ => None,
        }
    }

    /// Returns plane copy-cast settings when selected.
    pub const fn copy_cast(&self) -> Option<PlaneCopyCastSettings> {
        match self.stage {
            Some(PlaneStageSettings::CopyCast(s)) => Some(s),
            _ => None,
        }
    }
}

impl Default for PlaneCompositionSettings {
    fn default() -> Self {
        Self::DEFAULT
    }
}
