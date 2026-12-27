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
    AtomicDestination, BoxedTileTensor, ContractBindMeta, ExtraOperands,
    ExtraOperandsInnerCompilationArg, ExtraOperandsInnerLaunch, HypercubeExchange,
    HypercubeMergeArgs, KernelOperands, KernelOperandsLaunch, LaunchOperands, PartitioningArg,
    PreparedLaunch, PreparedSink, RawOutputs, RawOutputsInnerCompilationArg, RawOutputsLaunch,
    RawTensor, RawTensorLaunch, SinkBinding, SinkOperands, SinkValidationInput, VoidDestination,
};
pub use plan::ExecutionPlan;
pub use planning::{
    AttentionBackwardMicrokernel, AttentionMicrokernel, ContractMicrokernel,
    CubeRegionContractKind, CubeRegionContractNode, CubeStagedContractNode, CubeWindowContractNode,
    DomainTransformMicrokernel, HypercubeShuffleContractNode, MapMicrokernel,
    MicrokernelComposition, MicrokernelNode, Nvfp4OutputLayoutKind, PlaneWindowContractNode,
    ReduceMicrokernel, RegionEpilogue, StagePlan, StageProblem,
};
pub use prepare::contract::cube_shuffle::CUBE_SHUFFLE_REGION_PACKED_RHS_ONLY;
pub use prepare::contract::epilogue::{
    REGION_AMAX_ATOMIC_UNSUPPORTED, REGION_NVFP4_BOX_N_UNALIGNED, REGION_NVFP4_LAYOUT_UNSERVED,
    REGION_NVFP4_NEEDS_E2M1_CONVERSION, REGION_NVFP4_NEEDS_E4M3_CONVERSION,
    REGION_NVFP4_OUT_ELEMENT_UNSERVED, REGION_NVFP4_PLANE_WIDTH_UNALIGNED,
    REGION_PRODUCT_PAST_32_BITS, REGION_QUANTIZED_AMAX_UNSERVED, REGION_SCHEME_UNSERVED,
};
pub use prepare::row_reduce::ENCODED_STORE_NEEDS_CUBE;
pub use prepare::{WorkspaceBudget, WorkspaceLayout, WorkspacePolicy};
pub use problem::{Composable, CompositionRecorder};
pub use routines::{
    PackedTileRoute, cube_composition_kernel, hypercube_composition_kernel,
    plane_composition_kernel, unit_composition_kernel,
};
pub use select::{CostModelCoefficients, HardwareRates};
