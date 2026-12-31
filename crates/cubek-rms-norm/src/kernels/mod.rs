//! The RMS-norm family: `x / sqrt(mean(x², last) + eps) · weight`, the square-sum in `f32`
//! whatever the rows' element.
//!
//! Each candidate prepares and executes through `cubek-compose`'s canonical scope routines over
//! [`RmsNormRoutineProblem`]'s [`Composable`](cubek_compose::Composable) problem graph: a group
//! of cube units (the floor on every device), a single plane per row, or a cube of planes per row.

mod amax;
mod call;
mod candidate;
mod key;
mod prepared;
mod problem;
mod residual;
mod sink;
mod tensors;

pub use call::*;
pub use candidate::*;
pub use key::*;
pub use prepared::*;
pub use problem::*;
pub use sink::*;
pub use tensors::*;
