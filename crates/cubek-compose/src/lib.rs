//! Problem composition, planning into staged plans, scope settings, compile-time blueprints,
//! cost-model prediction, launch preparation, and output-sink validation.
//!
//! Public facades:
//! - [`problem::ProblemComposition`]: pure, mechanism-free DAG of elementary problem nodes over
//!   one shared [`cubecl::tile::Space`].
//! - [`StageProblem`]: single-launch subgraph extracted from a [`problem::ProblemComposition`].
//! - [`ExecutionPlan`]: plans a [`Composable`] problem, or an explicit
//!   [`problem::ProblemComposition`] and [`cubek_std::operand::OperandBindingSpec`] slice, into
//!   one or more [`StagePlan`]s.
//! - [`Candidate`]: enumerates, prepares, estimates, and ranks hardware-admitted scope settings
//!   for a [`StagePlan`].
//! - [`PreparedLaunch`]: holds a validated, client-independent launch ready for execution.
//! - [`PreparedSink`]: holds a validated, bound sink launch implementing
//!   [`cubecl::tile::launch::SinkLaunch`] with peer-agreement checks.

pub mod blueprint;
pub mod candidate;
pub mod plan;
pub mod problem;
pub mod settings;

mod launch;
mod planning;
mod prepare;
mod select;

pub use blueprint::CompositionBlueprint;
pub use candidate::Candidate;
pub use launch::{
    BoxedTileTensor, ExtraOperands, ExtraOperandsInnerCompilationArg, ExtraOperandsInnerLaunch,
    HypercubeExchange, KernelOperands, KernelOperandsLaunch, LaunchOperands, PackedTileRoute,
    PartitioningArg, PreparedLaunch, PreparedSink, RawOutputs, RawOutputsInnerCompilationArg,
    RawOutputsLaunch, RawTensor, RawTensorLaunch, SinkBinding, SinkValidationInput,
    VoidDestination, cube_composition_kernel, hypercube_composition_kernel,
    plane_composition_kernel, unit_composition_kernel,
};
pub use plan::ExecutionPlan;
pub use planning::{
    AttentionBackwardMicrokernel, AttentionMicrokernel, ContractMicrokernel, MapMicrokernel,
    MicrokernelComposition, MicrokernelNode, ReduceMicrokernel, StagePlan, StageProblem,
};
pub use problem::Composable;
pub use select::{CostModelCoefficients, HardwareRates};
