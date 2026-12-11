//! The SwiGLU microkernels launched alone: a cube's runs of fused rows ([`cube`]), and a cube
//! gating a Region of a product drained into its shared memory ([`region`]).

mod cube;
mod region;

pub use cube::*;
pub use region::*;
