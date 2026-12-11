//! Hypercube routines: several cubes share a box of the output, each contracting its own run of
//! `K`, the sum reaching the output once, added up by the last cube to arrive
//! ([`HypercubeLastArrivalMatmulRoutine`]).

mod blueprint;
mod last_arrival;

pub use last_arrival::{
    HypercubeLastArrivalMatmulRoutine, HypercubeLastArrivalMatmulRoutineBlueprint,
    HypercubeLastArrivalMatmulRoutineSettings,
};
pub(crate) use last_arrival::hypercube_last_arrival_matmul_kernel;
