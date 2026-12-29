//! Cube-scope composition settings ([`CubeCompositionSettings`]), row-reduction mode
//! ([`CubeRowReduceMode`]), top-`k` selection method ([`CubeTopKMethod`]), windowed contraction
//! knobs ([`CubeWindowedContractSettings`]), and tiled contraction knobs ([`CubeTiledContractSettings`],
//! [`CubeFillEngineKind`], [`CubeTiledStoreKind`], [`CubeShuffleStoreKind`]).

use core::num::NonZeroUsize;

use cubecl::tile::space::CubeOrder;
use cubek_microkernel::matmul::cube::{
    CubeShuffleMatmulMicrokernelSettings, CubeStagedIntegerMatmulMicrokernelSettings,
    CubeStagedMatmulMicrokernelSettings, CubeStagedRegistersMatmulMicrokernelSettings,
    MatmulPlaneLayout, MatmulUnitLayout,
};
use cubek_microkernel::matmul::unit::UnitRegistersMatmulMicrokernelSettings;
use cubek_std::algebra::{NanOrder, TopKOrder};

use super::dual_contract::{CubeDualContractGradSettings, CubeDualContractSettings};

/// Cube-scope fused row-reduction variant selected by [`CubeCompositionSettings`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum CubeRowReduceMode {
    /// Selects plane-based cube row reduction when supported, falling back to unit groups.
    #[default]
    Auto,
    /// Requires plane-based cube row reduction, declining when the device cannot run it.
    Plane,
    /// Selects unit-group cube row reduction.
    Groups,
}

/// Top-`k` selection algorithm selected for cube and hypercube selection launches.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum CubeTopKMethod {
    /// Chooses register selection for small static `k` and radix histogram selection otherwise.
    #[default]
    Auto,
    /// Forces register-resident top-`k` carrier reduction.
    Register,
    /// Forces shared-memory radix histogram top-`k` selection.
    Radix,
}

/// Copy engine policy selecting how a cube-staged contraction fills its shared-memory stages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum CubeFillEngineKind {
    /// Uses TMA when supported and landing every stage, falling back to the device's default
    /// unit or async-copy fill otherwise.
    #[default]
    Auto,
    /// Requires TMA bulk tensor copies to fill every stage.
    Tma,
}

/// Output store mechanism used by a cube-staged tiled contraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum CubeTiledStoreKind {
    /// Each compute plane stores its own accumulator fragments directly.
    #[default]
    Fragments,
    /// Compute planes drain the whole cube box into shared memory and store it via TMA.
    Tma,
    /// Compute planes drain the whole cube box into shared memory for region handoff or a fused
    /// region epilogue.
    Region,
}

/// Output delivery mode used by a cube-scope shuffle contraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum CubeShuffleStoreKind {
    /// Writes each cube's reduced output directly to its destination.
    #[default]
    Direct,
    /// Drains each cube's whole output box into shared memory for region handoff or a fused
    /// region epilogue.
    Region,
}

/// Tunable knobs for a cube-scope staged contraction launch (such as staged tiled convolution).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeContractSettings {
    /// Underlying cube-staged matmul microkernel settings (fragment grid, planes, pipelining,
    /// stage layout).
    pub microkernel: CubeStagedMatmulMicrokernelSettings,
    /// Matrix instruction row count requested from the hardware.
    pub instruction_row_count: NonZeroUsize,
    /// Planes per cube laid across the outer batch/group dimension.
    pub across_plane_count: NonZeroUsize,
    /// Maximum instruction steps along the contraction axis held in one shared-memory stage.
    pub stage_step_count: NonZeroUsize,
    /// Whether operand loads are forced to scalar width `1` instead of the widest admitted width.
    pub vector_width_one: bool,
    /// Whether batch and output spatial axes are flattened into one combined dimension.
    pub flatten_spatial: bool,
}

/// Tunable knobs for a cube-scope windowed contraction whose units each contract a block in their
/// registers out of shared stages, for elements the device has no matrix instruction for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeUnitsContractSettings {
    /// The block each unit holds.
    pub block: UnitRegistersMatmulMicrokernelSettings,
    /// Units a plane lays along the rows and the columns.
    pub units: MatmulUnitLayout,
    /// Planes a cube lays along the rows and the columns.
    pub planes: MatmulPlaneLayout,
    /// Block steps of the contraction one stage holds at most.
    pub stage_step_count: NonZeroUsize,
}

/// Tunable knobs for a cube-scope windowed contraction launch, by what contracts its stages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CubeWindowedContractSettings {
    /// The device's matrix instruction.
    Staged(CubeContractSettings),
    /// The units' registers, for elements the device has no matrix instruction for.
    Units(CubeUnitsContractSettings),
}

/// Tunable knobs for a cube-scope tiled contraction launch (staged, WGMMA, staged for registers,
/// or shuffle).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CubeTiledContractSettings {
    /// Cube-scope staged contraction with configurable copy engine, filler planes, store mode,
    /// and cube traversal order.
    Staged {
        /// Underlying cube-staged matmul microkernel knobs.
        microkernel: CubeStagedMatmulMicrokernelSettings,
        /// Copy engine policy filling shared-memory stages.
        fill_engine: CubeFillEngineKind,
        /// Number of dedicated planes set aside to issue stage fills (`0` when compute planes
        /// fill their own stages).
        filling_planes_count: usize,
        /// Mechanism draining and storing each cube's completed output box.
        store: CubeTiledStoreKind,
        /// Order in which cubes traverse output boxes.
        cube_order: CubeOrder,
    },
    /// Cube-scope plane-group (WGMMA) staged contraction filled by one TMA filler plane.
    StagedWgmma {
        /// Underlying cube-staged matmul microkernel knobs (requiring a plane-group holder).
        microkernel: CubeStagedMatmulMicrokernelSettings,
        /// Order in which cubes traverse output boxes.
        cube_order: CubeOrder,
    },
    /// Cube-scope staged contraction whose units contract in their registers, for devices without
    /// a matrix instruction.
    StagedRegisters {
        /// Underlying microkernel knobs.
        microkernel: CubeStagedRegistersMatmulMicrokernelSettings,
    },
    /// Cube-scope staged contraction of two inputs in 8-bit integers by packed dot products, for
    /// devices without a matrix instruction.
    StagedInteger {
        /// Underlying microkernel knobs.
        microkernel: CubeStagedIntegerMatmulMicrokernelSettings,
    },
    /// Cube-scope shuffle contraction splitting `K` across a cube's planes.
    Shuffle {
        /// Underlying cube-shuffle matmul microkernel knobs.
        microkernel: CubeShuffleMatmulMicrokernelSettings,
        /// Optional cap on launched cubes per hardware worker (persistent column walk).
        cubes_per_worker_count: Option<NonZeroUsize>,
        /// Output delivery mode (direct destination write or whole-box region handoff).
        store: CubeShuffleStoreKind,
    },
}

/// Tunable knobs for a cube-scope composition launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeCompositionSettings {
    /// Number of compute planes (or unit groups) spawned per cube.
    pub planes_per_cube_count: u32,
    /// Variant used when preparing a cube-scope fused row-reduction stage.
    pub row_reduce: CubeRowReduceMode,
    /// Target units per group for unit-group row and pointwise map microkernels; uses the
    /// microkernel default when `None`.
    pub units_per_group_count: Option<NonZeroUsize>,
    /// Target lines processed per unit in a pointwise map microkernel; uses the microkernel
    /// default when `None`.
    pub lines_per_unit_count: Option<NonZeroUsize>,
    /// Output rows walked per plane for 2-D windowed reductions; uses the default when `None`.
    pub rows_per_plane_count: Option<usize>,
    /// Output columns walked per unit for 2-D windowed reductions; uses the default when `None`.
    pub cols_per_unit_count: Option<usize>,
    /// Unit channel run for 2-D resampled windowed contractions; solved from channel count and
    /// plane width when `None`.
    pub channel_block_count: Option<usize>,
    /// Whether resampled windowed contractions stage their gathered input through shared memory.
    pub stage_input: bool,
    /// Selection algorithm used for top-`k` reductions in cube scope.
    pub top_k_method: CubeTopKMethod,
    /// Output ordering applied by radix top-`k` selections in cube scope.
    pub top_k_order: TopKOrder,
    /// Total ordering convention applied to IEEE floating-point NaN inputs in radix top-`k`.
    pub top_k_nan_order: NanOrder,
    /// Contraction layout settings for cube-scope windowed contractions; the device's default on
    /// its matrix instruction when `None`.
    pub contract: Option<CubeWindowedContractSettings>,
    /// Contraction layout settings for cube-scope tiled contractions (staged, WGMMA, or shuffle),
    /// when applicable.
    pub tiled_contract: Option<CubeTiledContractSettings>,
    /// Dual-contraction knobs for cube-scope forward dual contractions, when applicable.
    pub dual_contract: Option<CubeDualContractSettings>,
    /// Dual-contraction-gradient knobs for cube-scope staged adjoint walks, when applicable.
    pub dual_contract_grad: Option<CubeDualContractGradSettings>,
}

impl CubeCompositionSettings {
    /// Baseline cube-scope configuration with eight compute planes and automatic row-reduction
    /// variant selection.
    pub const DEFAULT: Self = Self {
        planes_per_cube_count: 8,
        row_reduce: CubeRowReduceMode::Auto,
        units_per_group_count: None,
        lines_per_unit_count: None,
        rows_per_plane_count: None,
        cols_per_unit_count: None,
        channel_block_count: None,
        stage_input: false,
        top_k_method: CubeTopKMethod::Auto,
        top_k_order: TopKOrder::Score,
        top_k_nan_order: NanOrder::Highest,
        contract: None,
        tiled_contract: None,
        dual_contract: None,
        dual_contract_grad: None,
    };
}

impl Default for CubeCompositionSettings {
    fn default() -> Self {
        Self::DEFAULT
    }
}
