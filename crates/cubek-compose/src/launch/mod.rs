//! Launch-boundary operands, validation helpers, kernels, and prepared facades.

pub mod cube_sink_launcher;
pub mod hypercube_sink_launcher;
pub mod kernels;
pub mod operands;
pub mod plane_sink_launcher;
pub mod prepared;
pub mod prepared_sink;
pub mod raw_outputs;
pub mod raw_tensor;
pub mod sink_binding;
pub mod sink_launcher;
pub mod sink_validator;
pub mod unit_sink_launcher;
pub mod void_destination;

pub use cube_sink_launcher::CubeSinkBinding;
pub use hypercube_sink_launcher::{HypercubeSinkBinding, zero_arrival_counters};
pub use kernels::cube::cube_composition_kernel;
pub use kernels::hypercube::hypercube_composition_kernel;
pub use kernels::packed_route::PackedTileRoute;
pub use kernels::plane::plane_composition_kernel;
pub use kernels::unit::unit_composition_kernel;
pub use operands::{KernelOperands, KernelOperandsLaunch, PartitioningArg};
pub use plane_sink_launcher::PlaneSinkBinding;
pub use prepared::{LaunchOperands, PreparedLaunch};
pub use prepared_sink::PreparedSink;
pub use raw_outputs::{RawOutputs, RawOutputsLaunch};
pub use raw_tensor::{RawTensor, RawTensorLaunch};
pub use sink_binding::SinkBinding;
pub use sink_validator::SinkValidationInput;
pub use unit_sink_launcher::UnitSinkBinding;
pub use void_destination::VoidDestination;
