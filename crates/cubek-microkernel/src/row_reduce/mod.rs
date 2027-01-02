//! Generic `Map -> Reduce -> Map` row-reduction microkernels, one folder per scope ([`plane`],
//! [`cube`]), parameterized by a compile-time [`RowReduceProgram`].
//!
//! Each owner reads its row once into registers, maps each line through the program's prologue in
//! `f32`, combines partials across units under the program's monoid, evaluates a per-row scalar
//! post-reduction map, and maps the held lines together with the post-reduction scalar and an
//! optional auxiliary tile through the program's epilogue before writing out through
//! [`OwnerLines`](crate::row_store::OwnerLines) or [`CubeStore`](crate::row_store::CubeStore).

pub mod cube;
mod dimensions;
mod held_row;
mod operand;
pub mod plane;
mod program;
mod work_item;

pub use dimensions::{B, D, R};
pub use held_row::window_optional;
pub use operand::{RowReduceAuxTiles, RowReduceOperand, RowReduceOperands};
pub use program::{MAX_ROW_REDUCE_AUX_COUNT, RowReduceProgram, RowReduceSecondPass};
pub use work_item::RowReduceWorkItem;
