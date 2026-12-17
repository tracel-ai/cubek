//! Launch-boundary operands, validation helpers, kernels, and prepared facades.

pub mod cube_sink_launcher;
pub mod kernels;
pub mod operands;
pub mod prepared;
pub mod prepared_sink;
pub mod sink_launcher;
pub mod sink_validator;

pub use cube_sink_launcher::CubeSinkBinding;
pub use kernels::cube::cube_composition_kernel;
pub use operands::{KernelOperands, KernelOperandsLaunch, PartitioningArg};
pub use prepared::{LaunchOperands, PreparedLaunch};
pub use prepared_sink::PreparedSink;
pub use sink_validator::SinkValidationInput;
