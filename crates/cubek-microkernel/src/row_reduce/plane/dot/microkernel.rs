use cubecl::tile::{Region, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// One plane's rows, one row per unit: `out = Σ_d lhs · rhs`, summed in `EA` with zero plane
/// shuffles. Each tile is windowed to `plane`.
#[cube]
pub fn plane_row_dot<EA: Float>(plane: &Region, out: &Tile, lhs: &Tile, rhs: &Tile) {
    for unit in plane {
        // A tile's clone is a handle to the same cells: the dot product lands in `out`.
        let mut out = out.at(&unit);
        out.dot::<EA>(&lhs.at(&unit), &rhs.at(&unit));
    }
}
