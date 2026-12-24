//! Launch-boundary operands, validation helpers, kernels, and prepared facades.

pub mod boxed_tile;
pub mod kernels;
pub mod operands;
pub mod prepared;
pub mod prepared_sink;
pub mod raw_outputs;
pub mod raw_tensor;
pub mod sink_binding;
pub mod sink_launcher;
pub mod sink_validator;
pub mod void_destination;

pub use boxed_tile::BoxedTileTensor;
pub use kernels::cube::cube_composition_kernel;
pub use kernels::hypercube::hypercube_composition_kernel;
pub use kernels::packed_route::PackedTileRoute;
pub use kernels::plane::plane_composition_kernel;
pub use kernels::unit::unit_composition_kernel;
pub use operands::{
    ExtraOperands, ExtraOperandsInnerCompilationArg, ExtraOperandsInnerLaunch, KernelOperands,
    KernelOperandsLaunch, PartitioningArg,
};
pub use prepared::{LaunchOperands, PreparedLaunch};
pub use prepared_sink::PreparedSink;
pub use raw_outputs::{RawOutputs, RawOutputsInnerCompilationArg, RawOutputsLaunch};
pub use raw_tensor::{RawTensor, RawTensorLaunch};
pub use sink_binding::{HypercubeExchange, SinkBinding};
pub use sink_validator::SinkValidationInput;
pub use void_destination::VoidDestination;
