//! A convolution over any number of spatial dims as one tile contraction over a gathered input: the
//! forward, the weight gradient and the data gradient share one space and one projection of the
//! input, with the roles of the dimensions moved ([`ConvolutionOperation`]). The data gradient at a
//! stride splits each strided dim into phases, one stride-1 convolution a residue of the tap.
//!
//! Activations are channels last and the weight and its gradient `[co, taps.., ci]`. The routines
//! in `routines` are what runs, one folder per scope.

mod bias_transform;
mod binding;
mod blueprint;
mod candidate;
mod convolution;
mod decline;
mod key;
mod launch;
mod partitioning;
mod prepared;
mod problem;
mod roles;
mod routines;
mod spatial;
mod staging;
mod tensors;
mod tile_launch;

pub use bias_transform::{
    BiasTransform, BiasTransformArg, BiasTransformArgLaunch, BiasTransformOperand,
};
pub use candidate::CubeStagedConvCandidate;
pub use convolution::{ConvStrategy, Convolution};
pub use decline::ConvDecline;
pub use key::CubeStagedConvTuneKey;
pub use partitioning::ConvCoverage;
pub use prepared::CubeStagedConvPrepared;
pub use problem::ConvBias;
pub use roles::ConvFlatten;
pub use routines::{
    ConvRoutineKind, CubeStagedConvSettings, PlaneWindowConvRoutine, PlaneWindowConvSettings,
};
pub use spatial::SpatialDim;
pub use tensors::{ConvOutOperand, ConvTensors};
pub use tile_launch::ConvTileLaunch;

pub(crate) use binding::ConvBinding;
pub(crate) use blueprint::TileConvBlueprint;
pub(crate) use launch::ConvRoutine;
pub(crate) use partitioning::{ConvPartitioning, ConvTiles, InstructionShape};
pub(crate) use problem::{B, CI, CO, ConvDimension, ConvProblem, G, P, SpatialDimCount};
pub(crate) use roles::{
    ChannelAxis, ConvChannelOperands, ConvGather, ConvGrouping, ConvPhasing, ConvRoles,
};
pub(crate) use routines::CubeStagedConvRoutine;
pub(crate) use staging::ConvStaging;
