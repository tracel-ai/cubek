//! Problem composition, compilation into staged plans, scope settings, compile-time blueprints,
//! cost-model prediction, launch preparation, and output-sink validation.
//!
//! Public facades:
//! - [`ExecutionPlan`]: compiles a [`problem::ProblemComposition`] and
//!   [`cubek_std::operand::OperandBindingSpec`] slice into one or more [`StagePlan`]s.
//! - [`Candidate`]: enumerates, prepares, estimates, and ranks hardware-admitted scope settings
//!   for a [`StagePlan`].
//! - [`PreparedLaunch`]: holds a validated, client-independent launch ready for execution.
//! - [`PreparedSink`]: holds a validated, bound sink launch implementing
//!   [`cubecl::tile::launch::SinkLaunch`] with peer-agreement checks.

pub mod blueprint;
pub mod candidate;
pub mod plan;
pub mod problem;
pub mod relayout;
pub mod settings;

mod compile;
mod launch;
mod prepare;
mod select;

pub use blueprint::CompositionBlueprint;
pub use candidate::Candidate;
pub use compile::{
    AttentionBackwardMicrokernel, AttentionMicrokernel, ContractMicrokernel, MapMicrokernel,
    MicrokernelComposition, MicrokernelNode, Pattern, ReduceMicrokernel, RowNormMicrokernel,
    StagePlan, StageProblem,
};
pub use launch::{
    CubeSinkBinding, HypercubeSinkBinding, KernelOperands, KernelOperandsLaunch, LaunchOperands,
    PackedTileRoute, PartitioningArg, PlaneSinkBinding, PreparedLaunch, PreparedSink, RawOutputs,
    RawOutputsLaunch, RawTensor, RawTensorLaunch, SinkBinding, SinkValidationInput,
    UnitSinkBinding, VoidDestination, cube_composition_kernel, hypercube_composition_kernel,
    plane_composition_kernel, unit_composition_kernel, zero_arrival_counters,
};
pub use plan::ExecutionPlan;
pub use relayout::{CubeRelayoutRoutineSettings, Relayout, RelayoutStrategy};
pub use select::{CostModelCoefficients, HardwareRates};
