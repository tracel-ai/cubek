//! A convolution over any number of spatial dims as one tile contraction over a gathered input: the
//! forward, the weight gradient and the data gradient share one space and one projection of the
//! input, with the roles of the dimensions moved ([`ConvolutionOperation`](crate::components::ConvolutionOperation)). The data gradient at a
//! stride splits each strided dim into phases, one stride-1 convolution a residue of the tap. A
//! depthwise forward is the same contraction over its taps alone, its channels a dimension of every
//! operand.
//!
//! Activations are channels last and the weight and its gradient `[co, taps.., ci]`. All launches
//! prepare and execute through `cubek-compose`.

mod binding;
mod candidate;
mod decline;
mod key;
mod launcher;
mod partitioning;
mod prepared;
mod preparer;
mod problem;
mod roles;
mod routines;
mod spatial;
mod split;
mod tensors;

pub use candidate::CubeStagedConvCandidate;
pub use decline::ConvDecline;
pub use key::CubeStagedConvTuneKey;
pub use partitioning::ConvCoverage;
pub use prepared::CubeStagedConvPrepared;
pub use problem::ConvBias;
pub use roles::ConvFlatten;
pub use routines::{ConvRoutineKind, CubeStagedConvSettings, CubeUnitsConvSettings};
pub use spatial::SpatialDim;
pub use split::SplitWeightGrad;
pub use tensors::ConvTensors;

pub(crate) use binding::ConvBinding;
pub(crate) use launcher::ConvLauncher;
pub(crate) use partitioning::InstructionShape;
pub(crate) use preparer::CubeStagedConvPreparer;
pub(crate) use problem::{B, CI, CO, ConvDimension, ConvProblem, G, P, SpatialDimCount};
pub(crate) use roles::{
    ChannelAxis, ConvChannelOperands, ConvGather, ConvGrouping, ConvPhasing, ConvRoles,
};
