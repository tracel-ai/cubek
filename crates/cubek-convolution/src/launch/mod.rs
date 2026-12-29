mod base;
mod inputs;
mod strategy;

pub use base::launch_ref;
pub use inputs::{
    ConvolutionArgs, ConvolutionInputs, SpatialExtent, SpatialPosition, SpatialWindow, TapCount,
    TapIndex,
};
pub use strategy::Strategy;
