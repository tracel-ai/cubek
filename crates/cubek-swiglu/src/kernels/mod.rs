//! The SwiGLU family: `silu(gate) ⊙ up` over a fused `[gate | up]` row, in `f32` whatever the
//! rows' element.
//!
//! Standalone SwiGLU prepares and executes through `cubek-compose`'s canonical cube routine over
//! [`SwigluRoutineProblem`]'s [`Composable`](cubek_compose::Composable) problem graph; fused
//! gated-matmul SwiGLU lives in `gated`.

mod call;
mod candidate;
mod gated;
mod key;
mod prepared;
mod problem;
mod tensors;

pub use call::*;
pub use candidate::*;
pub use gated::*;
pub use key::*;
pub use prepared::*;
pub use problem::*;
pub use tensors::*;
