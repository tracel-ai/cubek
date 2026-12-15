use super::runs::{LhsRunPair, LhsRuns};
use cubecl::tile::{Region, Semiring, SoftwareMatmul, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// Each unit of `plane` writing `out = a · b` over its block as a memory window, whatever the cell
/// held: the leaf walks every contracted axis itself, the way a block whose operand a register
/// accumulator cannot step (a gathered one) is contracted.
///
/// # Assumptions
///
/// - `block` is the unit block the partitioning of `plane` cuts `out` into.
///
/// # Guarantees
///
/// - Each unit's block of `out` holds `a · b`, whatever it held.
#[cube]
pub fn plane_window_microkernel(
    plane: &Region,
    a: &Tile,
    b: &Tile,
    out: &Tile,
    #[comptime] block: SoftwareMatmul,
) {
    for unit in plane {
        let mut accumulator = out.at(&unit).accumulating(block, Semiring::SumProd);
        accumulator.mm(&a.at(&unit), &b.at(&unit));
    }
}

/// Each unit of `plane` writing `out = Σ a · b` over its block, summed over the runs of `a`: the
/// sum held in registers at `EA`, then drained.
///
/// # Assumptions
///
/// - `block` is the unit block the partitioning of `plane` cuts `out` into.
/// - Each step contracts one value where `a` or `b` is gathered or computed.
/// - Every run of `a` has the first's Space and line width.
///
/// # Guarantees
///
/// - Each unit's block of `out` holds the runs' products summed, whatever it held.
#[cube]
pub fn plane_window_runs_microkernel<EA: Float>(
    plane: &Region,
    a: &LhsRuns,
    b: &Tile,
    out: &Tile,
    #[comptime] block: SoftwareMatmul,
) {
    for unit in plane {
        let (lhs, rhs, window) = (a.first.at(&unit), b.at(&unit), out.at(&unit));
        let mut sum = window.register_accumulator::<EA>(&lhs, &rhs, block, Semiring::SumProd);
        sum.mma(&lhs, &rhs);
        contract_rest(&mut sum, &a.rest, &unit, &rhs);
        sum.drained_into(&window);
    }
}

/// `sum` plus the products of the runs of `rest` over `unit`'s box with `rhs`, where there are any.
#[cube]
fn contract_rest(sum: &mut Tile, rest: &ComptimeOption<LhsRunPair>, unit: &Region, rhs: &Tile) {
    #[comptime]
    match rest {
        ComptimeOption::Some(pair) => contract_pair(sum, pair, unit, rhs),
        ComptimeOption::None => {}
    }
}

#[cube]
fn contract_pair(sum: &mut Tile, pair: &LhsRunPair, unit: &Region, rhs: &Tile) {
    sum.mma(&pair.second.at(unit), rhs);
    sum.mma(&pair.third.at(unit), rhs);
}
