//! Unit-scope prefix scan microkernel.

use cubecl::tile::{Dimension, Monoid, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

use crate::indexing::{UNIT_START, UNIT_STRIDE};
use crate::scan::strided::scan_strided;

/// Compile-time facade for prefix scan microkernels (`Unit`, `Plane`, `Cube`).
#[derive(CubeType, Debug, Clone, PartialEq, Eq, Hash)]
pub struct ScanMicrokernel {
    #[cube(comptime)]
    pub dim: Dimension,
    #[cube(comptime)]
    pub monoid: Monoid,
    #[cube(comptime)]
    pub inclusive: bool,
}

impl ScanMicrokernel {
    /// Construct a [`ScanMicrokernel`] facade.
    pub fn new(dim: Dimension, monoid: Monoid, inclusive: bool) -> Self {
        Self {
            dim,
            monoid,
            inclusive,
        }
    }
}

#[cube]
impl ScanMicrokernel {
    /// Construct a device-side facade handle from comptime configuration `config`.
    pub fn from_comptime(#[comptime] config: ScanMicrokernel) -> Self {
        ScanMicrokernel {
            dim: comptime!(config.dim),
            monoid: comptime!(config.monoid),
            inclusive: comptime!(config.inclusive),
        }
    }

    /// Execute the prefix scan within one unit.
    pub fn run_unit(&self, input: &Tile, out: &mut Tile) {
        scan_strided(
            input,
            out,
            comptime!(self.dim),
            comptime!(self.monoid),
            comptime!(self.inclusive),
            UNIT_START,
            UNIT_STRIDE,
        );
    }

    /// Execute the prefix scan across one plane.
    pub fn run_plane(&self, input: &Tile, out: &mut Tile) {
        scan_strided(
            input,
            out,
            comptime!(self.dim),
            comptime!(self.monoid),
            comptime!(self.inclusive),
            UNIT_POS_PLANE as usize,
            PLANE_DIM as usize,
        );
    }

    /// Execute the prefix scan across one cube.
    pub fn run_cube(&self, input: &Tile, out: &mut Tile) {
        scan_strided(
            input,
            out,
            comptime!(self.dim),
            comptime!(self.monoid),
            comptime!(self.inclusive),
            UNIT_POS as usize,
            CUBE_DIM as usize,
        );
    }
}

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
