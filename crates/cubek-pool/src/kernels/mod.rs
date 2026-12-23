//! Max pooling as a composable problem lowered onto `cubek-compose`'s cube-scope routine: every
//! output position's window gathered from the input and reduced to its largest tap.

mod launch;
mod problem;
mod space;

pub use launch::*;
pub use problem::*;
pub use space::*;
