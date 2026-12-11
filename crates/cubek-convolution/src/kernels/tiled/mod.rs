//! A convolution over any number of spatial dims as one tile contraction over a gathered input: the
//! forward, the weight gradient and the data gradient share one space and one projection of the
//! input, with the roles of the dimensions moved ([`ConvolutionOperation`]). The data gradient at a
//! stride splits each strided dim into phases, one stride-1 convolution a residue of the tap.
//!
//! Activations are channels last and the weight and its gradient `[co, taps.., ci]`. The routines
//! in `routines` are what runs, one folder per scope.

mod bias;
mod binding;
mod candidate;
#[cfg(test)]
mod component_support;
mod decline;
mod epilogue;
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
mod spatial;
mod staging;
mod tensors;

pub use candidate::CubeStagedConvCandidate;
pub use decline::ConvDecline;
pub use epilogue::{ConvActivation, ConvEpilogue, ConvEpilogueTensors};
pub use key::CubeStagedConvTuneKey;
pub use partitioning::ConvCoverage;
pub use prepared::CubeStagedConvPrepared;
pub use problem::ConvBias;
pub use roles::ConvFlatten;
pub use routines::{
    ConvRoutineKind, ConvSpanTensors, ConvSpans, CubeStagedConvSettings, PlaneWindowConvSettings,
    UnitBlock, launch_spans,
};
pub use spatial::SpatialDim;
pub use tensors::ConvTensors;

pub(crate) use bias::{bias_tile, cube_bias_add, plane_bias_add_inside, wait_for_plane};
pub(crate) use binding::{ConvBinding, ConvLaunch};
pub(crate) use epilogue::{epilogue_width, plane_epilogue, plane_inside};
pub(crate) use launch::ConvRoutine;
pub(crate) use launcher::ConvLauncher;
pub(crate) use partitioning::{ConvPartitioning, ConvTiles, InstructionShape};
pub(crate) use placement::ConvPlacement;
pub(crate) use preparer::CubeStagedConvPreparer;
pub(crate) use problem::{B, CI, CO, ConvDimension, ConvProblem, G, OUT, P, SpatialDimCount};
pub(crate) use roles::{
    ChannelAxis, ConvChannelOperands, ConvGather, ConvGrouping, ConvPhasing, ConvRoles,
};
pub(crate) use routines::{CubeStagedConvBlueprint, CubeStagedConvRoutine};
pub(crate) use staging::ConvStaging;
