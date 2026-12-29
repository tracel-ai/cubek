//! The matmul problem, its element types, and the errors a launch can raise.

mod base;
mod cost;
mod elems;
mod error;
mod precision;

pub use base::*;
pub use cost::*;
pub use elems::*;
pub use error::*;
pub use precision::*;
