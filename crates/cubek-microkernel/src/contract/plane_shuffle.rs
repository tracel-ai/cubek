//! Plane- and cube-distributed shuffle contraction microkernel.

use cubecl::tile::{Dimension, Semiring, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

use crate::contract::strided::contract_strided;

/// Execute a single-task `PlaneShuffle` contraction on `lhs` and `rhs` into `out`.
///
/// Distributes output lines across every active unit of the enclosing cube (`UNIT_POS` /
/// `CUBE_DIM`), which equals `(UNIT_POS_PLANE, PLANE_DIM)` on a single-plane launch and avoids
/// inter-plane write races on multi-plane cube launches.
///
/// # Assumptions
///
/// - Every dimension in `contracted` belongs to `lhs.space()` and `rhs.space()` with matching
///   extent and is absent from `out.space()`.
///
/// # Guarantees
///
/// Writes `out = sum_{k in contracted} mul(lhs, rhs)` accumulated in `f32` under `semiring` with
/// every unit owning disjoint output lines.
#[cube]
pub fn plane_shuffle_contract_microkernel(
    lhs: &Tile,
    rhs: &Tile,
    out: &mut Tile,
    #[comptime] semiring: Semiring,
    #[comptime] contracted: Vec<Dimension>,
) {
    contract_strided(
        lhs,
        rhs,
        out,
        semiring,
        contracted,
        UNIT_POS as usize,
        CUBE_DIM as usize,
    );
}
