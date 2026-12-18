//! Launch-boundary operands, validation helpers, kernels, and prepared facades.

pub mod kernels;
pub mod operands;
pub mod prepared;
pub mod prepared_sink;
pub mod sink_binding;
pub mod sink_launcher;
pub mod sink_validator;

pub use kernels::cube::cube_composition_kernel;
pub use kernels::hypercube::hypercube_composition_kernel;
pub use kernels::plane::plane_composition_kernel;
pub use kernels::unit::unit_composition_kernel;
pub use operands::{KernelOperands, KernelOperandsLaunch, PartitioningArg};
pub use prepared::{LaunchOperands, PreparedLaunch};
pub use prepared_sink::PreparedSink;
pub use sink_binding::{HypercubeExchange, SinkBinding};
pub use sink_validator::SinkValidationInput;
