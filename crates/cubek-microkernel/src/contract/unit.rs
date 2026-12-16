//! Unit-scope register contraction microkernel.

use cubecl::tile::{Dimension, Semiring, SoftwareMatmul, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

use crate::contract::strided::contract_strided;
use crate::indexing::{UNIT_START, UNIT_STRIDE};

/// Register budget passed to `SoftwareMatmul` when `use_register_mma` is enabled.
const SOFTWARE_MMA_REGISTER_COUNT: usize = 64;

/// Execute a single-task `UnitRegisters` contraction on `lhs` and `rhs` into `out`.
///
/// # Assumptions
///
/// - Every dimension in `contracted` belongs to `lhs.space()` and `rhs.space()` with matching
///   extent and is absent from `out.space()`.
/// - When `use_register_mma` is `true`, `lhs`, `rhs`, and `out` are 2-D matrix tiles sharing one
///   contracted dimension compatible with `Tile::register_accumulator`.
///
/// # Guarantees
///
/// Writes `out = sum_{k in contracted} mul(lhs, rhs)` accumulated in `f32` under `semiring`.
#[cube]
pub fn unit_registers_contract_microkernel(
    lhs: &Tile,
    rhs: &Tile,
    out: &mut Tile,
    #[comptime] semiring: Semiring,
    #[comptime] contracted: Vec<Dimension>,
    #[comptime] use_register_mma: bool,
) {
    if comptime!(use_register_mma) {
        run_register_mma(lhs, rhs, out, semiring);
    } else {
        contract_strided(lhs, rhs, out, semiring, contracted, UNIT_START, UNIT_STRIDE);
    }
}

#[cube]
fn run_register_mma(lhs: &Tile, rhs: &Tile, out: &mut Tile, #[comptime] semiring: Semiring) {
    let mut acc = out.register_accumulator::<f32>(
        lhs,
        rhs,
        comptime!(SoftwareMatmul::with_register_budget(
            SOFTWARE_MMA_REGISTER_COUNT
        )),
        semiring,
    );
    acc.mm(lhs, rhs);
    let dst = out.clone();
    acc.drained_into(&dst);
}
