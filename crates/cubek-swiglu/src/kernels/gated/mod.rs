//! The gated product: `silu(lhs · gate) ⊙ (lhs · up)` in one launch, over a weight whose columns
//! hold a gate and an up in pairs ([`ColumnRoles::Pairs`](cubek_std::layout::ColumnRoles)).
//!
//! Each cube drains its Region of the product, every role of its columns, whole into shared
//! memory, and gates it there into the half-width output: the gate|up product never reaches
//! global memory. The routine is the TMA-stored staged matmul's with the box taken by a
//! destination (`GatedSwigluDestination`) rather than stored by the TMA engine.
//!
//! cubek measures nothing: a caller races the routine's settings
//! ([`CubeStagedGatedProductRoutine`]) on a call, keyed by [`GatedProductKey`].

mod call;
mod destination;
mod key;
mod nvfp4;
mod problem;
mod routine;
mod shuffle;
mod sink;

pub use call::*;
pub(crate) use destination::{GatedSwigluDestination, GatedSwigluOperand, GatedSwigluSinkOperand};
pub use key::*;
pub use nvfp4::*;
pub use problem::*;
pub use routine::*;
pub use shuffle::*;
pub use sink::*;
