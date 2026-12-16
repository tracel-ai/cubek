//! Unit-scope prefix scan microkernel.

use cubecl::tile::{Dimension, Monoid, Tile};
use cubecl::{self as cubecl, cube};

use crate::indexing::{UNIT_START, UNIT_STRIDE};
use crate::scan::strided::scan_strided;

/// Compute an inclusive or exclusive prefix scan of `input` along `dim` under `monoid` on one unit.
///
/// # Assumptions
///
/// `dim` belongs to `input.space()` and `input.space() == out.space()`.
///
/// # Guarantees
///
/// Writes every prefix-reduced element of `out` accumulated in `f32`.
#[cube]
pub fn unit_scan_microkernel(
    input: &Tile,
    out: &mut Tile,
    #[comptime] dim: Dimension,
    #[comptime] monoid: Monoid,
    #[comptime] inclusive: bool,
) {
    scan_strided(input, out, dim, monoid, inclusive, UNIT_START, UNIT_STRIDE);
}
