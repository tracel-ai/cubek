//! Cube-scope prefix scan microkernel.

use cubecl::tile::{Dimension, Monoid, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

use crate::scan::strided::scan_strided;

/// Compute an inclusive or exclusive prefix scan of `input` along `dim` across one cube.
///
/// # Assumptions
///
/// - `dim` belongs to `input.space()` and `input.space() == out.space()`.
/// - Either `dim` is the innermost dimension of `out.space()` or `out.vector_size() == 1`.
///
/// # Guarantees
///
/// Writes every prefix-reduced element of `out` accumulated in `f32` without inter-unit races.
#[cube]
pub fn cube_scan_microkernel(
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
        UNIT_POS as usize,
        CUBE_DIM as usize,
    );
}
