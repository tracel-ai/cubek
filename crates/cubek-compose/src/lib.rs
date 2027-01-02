//! Problem composition, planning into staged plans, scope settings, compile-time blueprints,
//! cost-model prediction, launch preparation, and output-sink validation.
//!
//! Public facades:
//! - [`problem::ProblemComposition`]: pure, mechanism-free DAG of elementary problem nodes over
//!   one shared [`cubecl::tile::Space`].
//! - [`CompositionRecorder`]: single-source recorder streaming a [`Composable`] description into a
//!   128-bit digest on cache hits or materializing a full [`problem::ProblemComposition`] on misses.
//! - [`StageProblem`]: single-launch subgraph extracted from a [`problem::ProblemComposition`].
//! - [`ExecutionPlan`]: plans a [`Composable`] problem, or an explicit
//!   [`problem::ProblemComposition`] and [`cubek_std::operand::OperandBindingSpec`] slice, into
//!   one or more [`StagePlan`]s.
//! - [`SharedBlueprint`]: reference-counted immutable blueprint handle with a precomputed 128-bit
//!   digest backing [`CompositionBlueprint`].
//! - [`Candidate`]: enumerates, prepares, estimates, and ranks hardware-admitted scope settings
//!   for a [`StagePlan`].
//! - [`PreparedLaunch`]: holds a shared, validated, client-independent launch ready for execution.
//! - [`PreparedSink`]: holds a validated, bound sink launch implementing
//!   [`cubecl::tile::launch::SinkLaunch`] with peer-agreement checks.
//! - [`AtomicDestination`]: destination facade writing kernel outputs via element-wise atomic
//!   accumulation.

pub mod blueprint;
pub mod candidate;
pub mod plan;
pub mod problem;
pub mod settings;

mod digest;
mod launch;
mod planning;
mod prepare;
mod routines;
mod select;

pub use blueprint::{CompositionBlueprint, SharedBlueprint};
pub use candidate::Candidate;
pub use launch::{
    AtomicDestination, BoxedTileTensor, ContractBindMeta, DualContractBindMeta,
    DualContractGradBindMeta, DualContractOperandBinding, ExtraOperands,
    ExtraOperandsInnerCompilationArg, ExtraOperandsInnerLaunch, HypercubeExchange,
    HypercubeMergeArgs, KernelOperands, KernelOperandsLaunch, LaunchOperands,
    OnlineSoftmaxMergeBindMeta, PartitioningArg, PreparedLaunch, PreparedSink, RawOutputs,
    RawOutputsInnerCompilationArg, RawOutputsLaunch, RawTensor, RawTensorLaunch, SinkBinding,
    SinkOperands, SinkValidationInput, StageBindMeta, VoidDestination,
};
pub use plan::ExecutionPlan;
pub use planning::{
    ContractMicrokernel, CubeDualContractGradKind, CubeDualContractGradNode, CubeDualContractKind,
    CubeDualContractNode, CubeRegionContractKind, CubeRegionContractNode, CubeStagedContractNode,
    CubeUnitsContractNode, CubeWindowContractNode, DomainTransformMicrokernel,
    HypercubeDualContractGradNode, HypercubeDualContractKind, HypercubeDualContractNode,
    HypercubeShuffleContractNode, MapMicrokernel, MicrokernelComposition, MicrokernelNode,
    Nvfp4OutputLayoutKind, PlaneDualContractGradKind, PlaneDualContractGradNode,
    PlaneWindowContractNode, ReduceMicrokernel, RegionEpilogue, StagePlan, StageProblem,
    UnitDualContractGradKind, UnitDualContractGradNode, UnitDualContractNode,
};
pub use prepare::contract::block_scaled::{
    BlockScaledStep, MATMUL_BLOCK_SCALED_STEP_UNWHOLE, MATMUL_SCALE_WORDS_IN_TILES,
};
pub use prepare::contract::cube_shuffle::CUBE_SHUFFLE_REGION_PACKED_RHS_ONLY;
pub use prepare::contract::cube_staged::{
    MATMUL_INDEX_UNREAD_BY_TMA, MATMUL_ONE_ELEMENT_ROWS_UNMOVED_BY_TMA,
    MATMUL_ROW_SCALES_IN_A_RING, MATMUL_TILE_LANDS_NO_TMA_BOX, REGION_OUTER_SCALES_BY_COLUMN,
    REGION_SCALES_NOT_IN_TILES,
};
pub use prepare::contract::cube_staged_integer::MATMUL_SLAB_ROW_SCALES_UNFACTORED;
pub use prepare::contract::cube_staged_registers::{MATMUL_RUNS_WITHIN_A_STEP, MATMUL_WORDS_SPLIT};
pub use prepare::contract::epilogue::{
    REGION_AMAX_ATOMIC_UNSUPPORTED, REGION_NVFP4_BOX_N_UNALIGNED, REGION_NVFP4_LAYOUT_UNSERVED,
    REGION_NVFP4_NEEDS_E2M1_CONVERSION, REGION_NVFP4_NEEDS_E4M3_CONVERSION,
    REGION_NVFP4_OUT_ELEMENT_UNSERVED, REGION_NVFP4_PLANE_WIDTH_UNALIGNED,
    REGION_PRODUCT_PAST_32_BITS, REGION_QUANTIZED_AMAX_UNSERVED, REGION_SCHEME_UNSERVED,
};
pub use prepare::contract::plane::{
    PLANE_SHUFFLE_PACKED_ROWS_WIDER_THAN_OUTPUT, PLANE_SHUFFLE_PERSISTENT_BATCHED,
};
pub use prepare::contract::specs::{
    MATMUL_ATOMIC_U32_UNSUPPORTED, MATMUL_BOX_OTHER_THAN_ROW_GROUP, MATMUL_GROUPED_ROWS_SWIZZLED,
    MATMUL_GROUPED_ROWS_UNREAD, MATMUL_INDEX_UNREAD, MATMUL_PACKED_WALK_PAST_K,
    MATMUL_ROLES_UNSUPPORTED, MATMUL_STORAGE_TILE_OVERHANGS, MATMUL_WORKSPACE_REQUIRED,
    MATMUL_WORKSPACE_TOO_SMALL, MATMUL_ZERO_EXTENT_UNSUPPORTED,
};
pub use prepare::dual_contract::{
    DUAL_CONTRACT_CUBES_UNMET, DUAL_CONTRACT_EXTENT_EMPTY, DUAL_CONTRACT_ONE_CUBE,
    DUAL_CONTRACT_PACKED_QUERIES_UNREAD, DUAL_CONTRACT_PACKED_UNREAD,
    DUAL_CONTRACT_STAGED_FIXUP_UNREAD, DUAL_CONTRACT_STAGED_PACKED_TRANSPOSED,
    DUAL_CONTRACT_STREAM_SCORE_RUNS, DUAL_CONTRACT_STREAM_UNSIZED,
    DUAL_CONTRACT_WORD_ALIGNMENT_UNMET, DUAL_CONTRACT_WORKSPACE_ABSENT,
    DUAL_CONTRACT_WORKSPACE_PAST_DEVICE, DUAL_CONTRACT_WORKSPACE_SHORT, PackedQueryGrid,
};
pub use prepare::dual_contract_grad::{
    DUAL_CONTRACT_GRAD_NO_ATOMIC_ADD, DUAL_CONTRACT_GRAD_ONE_HEAD_GROUP,
};
pub use prepare::map::{
    INDEX_COMPOSE_EMPTY, INDEX_COMPOSE_UNCOUNTED, STRIDED_CAST_EMPTY, STRIDED_CAST_UNCOUNTED,
};
pub use prepare::row_reduce::{
    ENCODED_STORE_NEEDS_CUBE, ROW_REDUCE_AMAX_ATOMIC_UNSUPPORTED, ROW_REDUCE_AMAX_NEEDS_PLAIN_STORE,
};
pub use prepare::{WorkspaceBudget, WorkspaceLayout, WorkspacePolicy};
pub use problem::{Composable, CompositionRecorder};
pub use routines::{
    PackedTileRoute, cube_composition_kernel, hypercube_composition_kernel,
    plane_composition_kernel, unit_composition_kernel,
};
pub use select::{CostModelCoefficients, HardwareRates};
