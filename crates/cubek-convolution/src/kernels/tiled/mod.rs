//! A convolution over any number of spatial dims as one tile contraction over a gathered input: the
//! forward, the weight gradient and the data gradient share one space and one projection of the
//! input, with the roles of the dimensions moved ([`ConvolutionOperation`]). The data gradient at a
//! stride splits each strided dim into phases, one stride-1 convolution a residue of the tap. A
//! depthwise forward is the same contraction over its taps alone, its channels a dimension of every
//! operand. A [`CausalSpanConv`] is that forward over sequences packed into one input, each reading
//! the past of its stream from a ring.
//!
//! Activations are channels last and the weight and its gradient `[co, taps.., ci]`. The routines
//! in `routines` are what runs, one folder per scope.

mod bias;
mod binding;
mod candidate;
#[cfg(test)]
mod component_support;
mod decline;
mod key;
mod launch;
mod launcher;
mod partitioning;
mod placement;
mod prepared;
mod preparer;
mod problem;
mod roles;
mod routines;
mod span;
mod spatial;
mod staging;
mod statement;
mod tensors;

pub use candidate::CubeStagedConvCandidate;
pub use decline::ConvDecline;
pub use key::CubeStagedConvTuneKey;
pub use partitioning::ConvCoverage;
pub use prepared::CubeStagedConvPrepared;
pub use problem::ConvBias;
pub use roles::ConvFlatten;
pub use routines::{ConvRoutineKind, CubeStagedConvSettings, PlaneSpanConvSettings, UnitBlock};
pub use span::{CausalSpanConv, CausalSpanConvStrategy, ConvSpanStatement, ConvSpanTensors};
pub use spatial::SpatialDim;
pub use statement::{ConvForwardStatement, ConvSpatialStatement, ConvTermStatement};
pub use tensors::ConvTensors;

pub(crate) use bias::{bias_tile, cube_bias_add, plane_bias_add_inside, wait_for_plane};
pub(crate) use binding::{ConvBinding, ConvLaunch};
pub(crate) use launch::ConvRoutine;
pub(crate) use launcher::ConvLauncher;
pub(crate) use partitioning::{ConvPartitioning, ConvTiles, InstructionShape};
pub(crate) use placement::ConvPlacement;
pub(crate) use preparer::CubeStagedConvPreparer;
pub(crate) use problem::{B, CI, CO, ConvDimension, ConvProblem, G, P, SpatialDimCount};
pub(crate) use roles::{
    ChannelAxis, ConvChannelOperands, ConvGather, ConvGrouping, ConvPhasing, ConvRoles,
    LoneChannelKind, ViewOrder,
};
pub(crate) use routines::{
    CubeStagedConvBlueprint, CubeStagedConvRoutine, PlaneSpanConvRoutine, PlaneWindowConvRoutine,
    PlaneWindowConvSettings,
};
pub(crate) use span::{ConvSpanProblem, TapOffsets};
pub(crate) use staging::ConvStaging;
pub(crate) use statement::DenseAxes;
