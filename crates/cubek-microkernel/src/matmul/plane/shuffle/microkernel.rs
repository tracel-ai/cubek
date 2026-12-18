use crate::matmul::plane::PlaneFragmentRowsAlong;
use crate::matmul::{MatmulOperands, MatmulRead};
use cubecl::tile::ops::matmul::Side;
use cubecl::tile::{Region, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// `sum += a · b` over one step of `plane`: each unit adds its block. The caller opens `sum` (a
/// `register_accumulator` of the unit's block, or a plane fragment accumulator), walks `K` and
/// drains it; the drain sums the units' partials across the plane. Each unit reads its window of
/// each operand as `reads` says. When `rows_along` is [`PlaneFragmentRowsAlong::N`], `b` fills the
/// instruction's `A` and `a` fills its `B`.
///
/// # Assumptions
///
/// - `step` is one step of the caller's walk over the plane's units, inside the regions `sum`,
///   `a` and `b` cover, and `reads` matches how `a` and `b` are bound.
/// - `sum` was opened with its rows along `rows_along`.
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
    #[comptime] rows_along: PlaneFragmentRowsAlong,
) {
    for unit in step {
        let mut unit_sum = sum.at(&unit);
        let b_unit = MatmulRead::leaf(&unit_sum, &b.at(&unit), reads.rhs);
        let a_unit = MatmulRead::leaf(&unit_sum, &a.at(&unit), reads.lhs);
        match rows_along {
            PlaneFragmentRowsAlong::M => unit_sum.mma(&a_unit, &b_unit),
            PlaneFragmentRowsAlong::N => unit_sum.mma(&b_unit, &a_unit),
        }
    }
}

/// `sum_0 += a · b_0` and `sum_1 += a · b_1` over one step of `plane`, reading `a` once per unit
/// into fragments shared across both roles.
///
/// # Assumptions
///
/// - `step` is one step of the caller's walk over `role_0`'s plane units, while `a`, `b_0`, `b_1`,
///   `sum_0`, and `sum_1` are positioned at the role level so `at(&unit)` skips the role axis and
///   applies only the plane K-step and unit levels.
/// - `sum_0` and `sum_1` were opened with identical shapes and `rows_along`.
///
/// # Guarantees
///
/// - `sum_0` accumulates `a · b_0` and `sum_1` accumulates `a · b_1` over `step`, with `a`'s
///   fragments loaded once per unit when the accumulator contracts through manual MMA.
#[cube]
#[allow(clippy::too_many_arguments)]
pub fn plane_shuffle_dual_role_microkernel(
    step: &Region,
    sum_0: &Tile,
    sum_1: &Tile,
    a: &Tile,
    b_0: &Tile,
    b_1: &Tile,
    #[comptime] reads: MatmulOperands<MatmulRead>,
    #[comptime] rows_along: PlaneFragmentRowsAlong,
) {
    for unit in step {
        let mut unit_sum_0 = sum_0.at(&unit);
        let mut unit_sum_1 = sum_1.at(&unit);
        let a_unit = MatmulRead::leaf(&unit_sum_0, &a.at(&unit), reads.lhs);
        let b_0_unit = MatmulRead::leaf(&unit_sum_0, &b_0.at(&unit), reads.rhs);
        let b_1_unit = MatmulRead::leaf(&unit_sum_1, &b_1.at(&unit), reads.rhs);
        match rows_along {
            PlaneFragmentRowsAlong::M => contract_dual_rows_m(
                &mut unit_sum_0,
                &mut unit_sum_1,
                &a_unit,
                &b_0_unit,
                &b_1_unit,
            ),
            PlaneFragmentRowsAlong::N => contract_dual_rows_n(
                &mut unit_sum_0,
                &mut unit_sum_1,
                &a_unit,
                &b_0_unit,
                &b_1_unit,
            ),
        }
    }
}

/// Contracts one unit step of paired roles with accumulator rows along `M`, loading `a` once
/// while both factors are still in memory so `deep_load` preserves `CodeRuns` for packed RHS.
#[cube]
fn contract_dual_rows_m(
    unit_sum_0: &mut Tile,
    unit_sum_1: &mut Tile,
    a_unit: &Tile,
    b_0_unit: &Tile,
    b_1_unit: &Tile,
) {
    let a_frags = unit_sum_0.factor_fragments(a_unit, b_0_unit, Side::Lhs);
    let b_0_frags = unit_sum_0.factor_fragments(a_unit, b_0_unit, Side::Rhs);
    unit_sum_0.mma(&a_frags, &b_0_frags);
    let b_1_frags = unit_sum_1.factor_fragments(a_unit, b_1_unit, Side::Rhs);
    unit_sum_1.mma(&a_frags, &b_1_frags);
}

/// Contracts one unit step of paired roles with accumulator rows along `N`, loading `a` once
/// while both factors are still in memory so `deep_load` preserves `CodeRuns` for packed RHS.
#[cube]
fn contract_dual_rows_n(
    unit_sum_0: &mut Tile,
    unit_sum_1: &mut Tile,
    a_unit: &Tile,
    b_0_unit: &Tile,
    b_1_unit: &Tile,
) {
    let a_frags = unit_sum_0.factor_fragments(b_0_unit, a_unit, Side::Rhs);
    let b_0_frags = unit_sum_0.factor_fragments(b_0_unit, a_unit, Side::Lhs);
    unit_sum_0.mma(&b_0_frags, &a_frags);
    let b_1_frags = unit_sum_1.factor_fragments(b_1_unit, a_unit, Side::Lhs);
    unit_sum_1.mma(&b_1_frags, &a_frags);
}
