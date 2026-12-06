//! The SwiGLU microkernels, one folder per scope ([`cube`]), and what every one of them shares:
//! the axes, the operands, the work item and the partitioning.
//!
//! `out = silu(gate) ⊙ up` over a fused row: the fused rows are one operand, `[r, c, h, d]`, its
//! columns in pairs of runs, a run of the gate then the same run of the up, along `c`, the two
//! runs of a pair along `h`, and the work item is a run of one row, both halves of it. A row laid
//! `[gate | up]` is one pair, its run the whole half, and leaves `c` out. Its owner reads each line of the run once from either half, computes `g · sigmoid(g) · u`
//! in `f32`, and writes the line. Nothing meets: an owner's units each take their lines and share
//! nothing, so a run is as long as its owner's units and lines make it, and a row is as many runs
//! as it takes.

pub mod cube;
mod gated;
mod operand;
mod partitioning;
mod work_item;

pub use operand::*;
pub use partitioning::*;
pub use work_item::*;
