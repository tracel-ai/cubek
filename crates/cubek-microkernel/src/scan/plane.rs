//! Plane-scope prefix scan microkernel.

use cubecl::tile::{Dimension, Monoid, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

use crate::scan::strided::scan_strided;

/// Compute an inclusive or exclusive prefix scan of `input` along `dim` across one plane.
///
/// # Assumptions
///
/// - `dim` belongs to `input.space()` and `input.space() == out.space()`.
/// - Either `dim` is the innermost dimension of `out.space()` or `out.vector_size() == 1`.
/// - Only one plane writes to `out`.
///
/// # Guarantees
///
/// Writes every prefix-reduced element of `out` accumulated in `f32` without inter-lane races.
#[cube]
pub fn plane_scan_microkernel(
    input: &Tile,
    out: &mut Tile,
    #[comptime] dim: Dimension,
    #[comptime] monoid: Monoid,
    #[comptime] inclusive: bool,
) {
    scan_strided(
        input,
        out,
        dim,
        monoid,
        inclusive,
        UNIT_POS_PLANE as usize,
        PLANE_DIM as usize,
    );
}
