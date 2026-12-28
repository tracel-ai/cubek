//! Forward interpolation lowered onto `cubek-compose`'s cube-scope routine: each output position
//! expands into a window of source taps, a gathered input tile supplies samples, procedural
//! separable weights weigh each tap, and the contraction sums the window into the output's
//! channels.

mod coordinate;
mod launch;
mod problem;
mod select;
mod space;
mod strategy;

pub use launch::*;
pub use problem::*;
pub use select::select;
pub use strategy::*;
