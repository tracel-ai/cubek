//! Unit-scope pointwise map microkernel.

use cubecl::tile::{Region, Tile};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_std::expr::ExprTree;

use crate::indexing::{UNIT_START, UNIT_STRIDE};
use crate::map::base::map_strided;

/// Compile-time facade for pointwise `ExprTree` map microkernels (`Unit`, `Plane`, `Cube`).
#[derive(CubeType, Debug, Clone, PartialEq, Eq, Hash)]
pub struct MapMicrokernel {
    #[cube(comptime)]
    pub expr: ExprTree,
}

impl MapMicrokernel {
    /// Construct a [`MapMicrokernel`] facade for `expr`.
    pub fn new(expr: ExprTree) -> Self {
        Self { expr }
    }
}

#[cube]
impl MapMicrokernel {
    /// Construct a device-side facade handle from comptime configuration `config`.
    pub fn from_comptime(#[comptime] config: MapMicrokernel) -> Self {
        MapMicrokernel {
            expr: comptime!(config.expr.clone()),
        }
    }

    /// Evaluate `self.expr` over `out` within one unit.
    pub fn run_unit(
        &self,
        region: &Region,
        inputs: &Sequence<Tile>,
        scalars: &Sequence<f32>,
        out: &mut Tile,
    ) {
        map_strided(
            region,
            inputs,
            scalars,
            out,
            comptime!(self.expr.clone()),
            UNIT_START,
            UNIT_STRIDE,
        );
    }

    /// Evaluate `self.expr` over `out` across one plane.
    pub fn run_plane(
        &self,
        region: &Region,
        inputs: &Sequence<Tile>,
        scalars: &Sequence<f32>,
        out: &mut Tile,
    ) {
        map_strided(
            region,
            inputs,
            scalars,
            out,
            comptime!(self.expr.clone()),
            UNIT_POS_PLANE as usize,
            PLANE_DIM as usize,
        );
    }

    /// Evaluate `self.expr` over `out` across one cube.
    pub fn run_cube(
        &self,
        region: &Region,
        inputs: &Sequence<Tile>,
        scalars: &Sequence<f32>,
        out: &mut Tile,
    ) {
        map_strided(
            region,
            inputs,
            scalars,
            out,
            comptime!(self.expr.clone()),
            UNIT_POS as usize,
            CUBE_DIM as usize,
        );
    }
}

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
