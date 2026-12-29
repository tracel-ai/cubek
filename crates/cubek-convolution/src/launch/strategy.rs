use std::fmt::Display;

use crate::{
    kernels::tiled::{ConvRoutineKind, SplitWeightGrad},
    launch::UnitStrategy,
};

/// How [`launch_ref`](crate::launch_ref) computes a convolution.
#[derive(Clone, Debug)]
pub enum Strategy {
    /// The forward, the weight backward or the data backward of a convolution over any number
    /// of spatial dims, with the channels in groups where the weight's input channels state them
    /// (not one input and one output channel a group), as one tile contraction over a gathered
    /// input, through the routine named. A forward bias is a vector of the output channels, in
    /// the output's element.
    Tile(ConvRoutineKind),
    /// [`Tile`](Strategy::Tile), a weight gradient cut along its batch into parts that are summed.
    SplitTile(SplitWeightGrad),
    /// F32 register-tiled implicit convolution, for devices without a usable
    /// accelerated matmul. Its forced tilings span regimes autotune chooses from.
    Unit(UnitStrategy),
}

impl Display for Strategy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Strategy::Tile(routine) => Display::fmt(routine, f),
            Strategy::SplitTile(split) => Display::fmt(split, f),
            Strategy::Unit(strategy) => Display::fmt(strategy, f),
        }
    }
}
