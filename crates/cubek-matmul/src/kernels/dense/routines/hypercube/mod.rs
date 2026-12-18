//! Hypercube routines: several cubes share a box of the output, each contracting its own run of
//! `K`, the sum reaching the output once, added up by the last cube to arrive
//! ([`HypercubeLastArrivalMatmulRoutine`], [`HypercubeShuffleLastArrivalMatmulRoutine`]).

mod blueprint;
mod last_arrival;
mod shuffle_last_arrival;

pub use last_arrival::{
    HypercubeLastArrivalBinding, HypercubeLastArrivalMatmulRoutine,
    HypercubeLastArrivalMatmulRoutineBlueprint, HypercubeLastArrivalMatmulRoutineSettings,
    HypercubeLastArrivalMatmulRoutineWalk,
};
pub use shuffle_last_arrival::{
    HypercubeShuffleLastArrivalMatmulRoutine, HypercubeShuffleLastArrivalMatmulRoutineBlueprint,
    HypercubeShuffleLastArrivalMatmulRoutineSettings,
};
