//! Unit-scope pointwise map microkernel.

use cubecl::tile::{Region, Tile};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_std::expr::ExprTree;

use crate::indexing::{UNIT_START, UNIT_STRIDE};
use crate::map::base::map_strided;

/// Evaluate `expr` over every element of `out` within a single unit.
///
/// # Assumptions
///
/// - `inputs` and `scalars` cover every `ExprInput` and `ScalarId` referenced by `expr`.
/// - Every `ExprNode::Restrict` dimension belongs to its input tile with in-bounds index.
///
/// # Guarantees
///
/// Writes `out[p] = eval(expr, inputs, scalars, coord(p))` for every point `p` in `out.space()`.
#[cube]
pub fn unit_map_microkernel(
    region: &Region,
    inputs: &Sequence<Tile>,
    scalars: &Sequence<f32>,
    out: &mut Tile,
    #[comptime] expr: ExprTree,
) {
    map_strided(region, inputs, scalars, out, expr, UNIT_START, UNIT_STRIDE);
}
