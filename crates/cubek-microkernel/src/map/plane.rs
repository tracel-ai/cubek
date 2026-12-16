//! Plane-scope pointwise map microkernel.

use cubecl::tile::{Region, Tile};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_std::expr::ExprTree;

use crate::map::base::map_strided;

/// Evaluate `expr` over every element of `out`, distributing output vector lines across all lanes
/// of the active plane.
///
/// # Assumptions
///
/// - `inputs` and `scalars` cover every `ExprInput` and `ScalarId` referenced by `expr`.
/// - Only one plane writes to `out`.
///
/// # Guarantees
///
/// Writes `out[p] = eval(expr, inputs, scalars, coord(p))` for every point `p` in `out.space()`.
#[cube]
pub fn plane_map_microkernel(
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
        UNIT_POS_PLANE as usize,
        PLANE_DIM as usize,
    );
}
