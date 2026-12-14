use cubecl::tile::{Region, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// `sum += a · b` over one step of a unit's block. The caller opens `sum` (a
/// `register_accumulator` of the block), walks `K` and drains it.
///
/// # Assumptions
///
/// - `step` is one step of the caller's walk, inside the regions `sum`, `a` and `b` cover.
///
/// # Guarantees
///
/// - `sum` holds what it held plus `a · b` over `step`; `a` and `b` are only read.
#[cube]
pub fn unit_registers_microkernel(step: &Region, sum: &Tile, a: &Tile, b: &Tile) {
    let mut sum_step = sum.at(step);
    sum_step.mma(&a.at(step), &b.at(step));
}
