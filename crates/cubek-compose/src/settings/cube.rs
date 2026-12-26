//! Cube-scope composition settings ([`CubeCompositionSettings`]), row-reduction mode
//! ([`CubeRowReduceMode`]), top-`k` selection method ([`CubeTopKMethod`]), and contraction knobs
//! ([`CubeContractSettings`]).

use core::num::NonZeroUsize;

use cubek_microkernel::matmul::cube::CubeStagedMatmulMicrokernelSettings;
use cubek_std::algebra::{NanOrder, TopKOrder};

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
    /// Contraction layout settings for cube-staged contractions, when applicable.
    pub contract: Option<CubeContractSettings>,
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
    };
}

impl Default for CubeCompositionSettings {
    fn default() -> Self {
        Self::DEFAULT
    }
}
