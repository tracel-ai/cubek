//! Cube-scope pointwise map microkernel.

use cubecl::tile::{Region, Tile};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_std::expr::ExprTree;

use crate::map::base::map_strided;

/// Evaluate `expr` over every element of `out`, distributing output vector lines across all units
/// of the cube.
///
/// # Assumptions
///
/// - `inputs` and `scalars` cover every `ExprInput` and `ScalarId` referenced by `expr`.
///
/// # Guarantees
///
/// Writes `out[p] = eval(expr, inputs, scalars, coord(p))` for every point `p` in `out.space()`.
#[cube]
pub fn cube_map_microkernel(
    region: &Region,
    inputs: &Sequence<Tile>,
    scalars: &Sequence<f32>,
    out: &mut Tile,
    #[comptime] expr: ExprTree,
) {
    map_strided(
        region,
        inputs,
        scalars,
        out,
        expr,
        UNIT_POS as usize,
        CUBE_DIM as usize,
    );
}
