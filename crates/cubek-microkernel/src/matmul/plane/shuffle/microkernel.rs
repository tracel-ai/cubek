use crate::matmul::{MatmulOperands, MatmulRead};
use cubecl::tile::{Region, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// `sum += a · b` over one step of `plane`: each unit adds its block. The caller opens `sum` (a
/// `register_accumulator` of the unit's block), walks `K` and drains it; the drain sums the units'
/// partials across the plane. Each unit reads its window of each operand as `reads` says.
///
/// # Assumptions
///
/// - `step` is one step of the caller's walk over the plane's units, inside the regions `sum`,
///   `a` and `b` cover, and `reads` matches how `a` and `b` are bound.
///
/// # Guarantees
///
/// - Each unit's block of `sum` holds what it held plus its share of `a · b` over `step`.
#[cube]
pub fn plane_shuffle_microkernel(
    step: &Region,
    sum: &Tile,
    a: &Tile,
    b: &Tile,
    #[comptime] reads: MatmulOperands<MatmulRead>,
) {
    for unit in step {
        let mut unit_sum = sum.at(&unit);
        let b_unit = MatmulRead::leaf(&unit_sum, &b.at(&unit), reads.rhs);
        let a_unit = MatmulRead::leaf(&unit_sum, &a.at(&unit), reads.lhs);
        unit_sum.mma(&a_unit, &b_unit);
    }
}
