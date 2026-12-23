//! The RMS-norm microkernel ([`cube`]), and what it builds on: the axes, the operands, the work
//! item, and the row an owner holds in its units' registers between its two passes.
//!
//! `out = x / sqrt(mean(x²) + eps) · weight` over the last dim: the work item is one row, and its
//! owner reads it once, squares it into a partial in `f32` as it lands, sums the partials of its
//! units in shared memory across a group of the cube's units
//! ([`cube::CubeGroupsRmsNormMicrokernel`]), and writes the row scaled out of the registers it read
//! it into.

pub mod cube;
mod dimensions;
mod held_row;
mod operand;
mod scale;
mod work_item;

pub use dimensions::{B, D, R};
pub use operand::{RmsNormOperand, RmsNormOperands};
pub use work_item::RmsNormWorkItem;
