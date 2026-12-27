//! The dense matmul problem, views, tensors, workspace descriptors, and per-scope settings.

mod binding;
mod cube_order;
mod inputs;
mod output;
mod partitioning;
mod problem;
mod routines;
mod tensors;
mod view;
mod workspace;

pub use binding::*;
pub use cube_order::*;
pub use inputs::*;
pub use output::*;
pub use partitioning::*;
pub use problem::*;
pub use routines::*;
pub use tensors::*;
pub use view::*;
pub use workspace::*;
