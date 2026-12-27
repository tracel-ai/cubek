//! The gated product: `silu(lhs · gate) ⊙ (lhs · up)` in one launch, over a weight whose columns
//! hold a gate and an up in pairs ([`ColumnRoles::Pairs`](cubek_std::layout::ColumnRoles)).
//!
//! Each cube drains its Region of the product, every role of its columns, whole into shared
//! memory, and gates it there into the half-width float or NVFP4 output through `cubek-compose`'s
//! canonical cube routine: the gate|up product never reaches global memory.
//!
//! cubek measures nothing: a caller races [`GatedCandidate`] schedules ([`GatedRoutineSettings`])
//! on a [`GatedProductCall`], keyed by [`GatedProductKey`].

mod call;
mod candidate;
mod key;
mod nvfp4;
mod prepared;
mod problem;
mod settings;
mod sink;

pub use call::*;
pub use candidate::*;
pub use key::*;
pub use nvfp4::*;
pub use prepared::*;
pub use problem::*;
pub use settings::*;
pub use sink::*;
