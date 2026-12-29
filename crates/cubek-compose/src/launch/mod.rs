//! Launch-boundary operands, destinations, validation helpers, and prepared facades.

pub mod atomic_destination;
pub mod bind_meta;
pub mod boxed_tile;
pub mod contract_meta;
pub mod extra_operands;
pub mod operands;
pub mod prepared;
pub mod prepared_sink;
pub mod raw_outputs;
pub mod raw_tensor;
pub mod sink_binding;
pub mod sink_launcher;
pub mod sink_validator;
pub mod void_destination;

pub use atomic_destination::AtomicDestination;
pub use bind_meta::{
    DualContractBindMeta, DualContractGradBindMeta, DualContractOperandBinding,
    OnlineSoftmaxMergeBindMeta, StageBindMeta,
};
pub use boxed_tile::BoxedTileTensor;
pub use contract_meta::ContractBindMeta;
pub use extra_operands::{
    ExtraOperands, ExtraOperandsInnerCompilationArg, ExtraOperandsInnerLaunch,
};
pub use operands::{KernelOperands, KernelOperandsLaunch, PartitioningArg};
pub use prepared::{HypercubeMergeArgs, LaunchOperands, PreparedLaunch};
pub use prepared_sink::PreparedSink;
pub use raw_outputs::{RawOutputs, RawOutputsInnerCompilationArg, RawOutputsLaunch};
#[allow(unused_imports, reason = "shared crate-internal cube helpers")]
pub use raw_outputs::{raw_owned, raw0_owned};
pub use raw_tensor::{RawTensor, RawTensorLaunch};
pub use sink_binding::{HypercubeExchange, SinkBinding, SinkOperands};
pub use sink_validator::SinkValidationInput;
pub use void_destination::VoidDestination;
