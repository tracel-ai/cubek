use crate::matmul::plane::plane_window_microkernel;
use cubecl::tile::{Region, SoftwareMatmul, Tile};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube};

/// Each unit of a plane writing `out = a · b` over its block as a memory window, whatever the cell
/// held: the leaf walks every contracted axis itself, the way a block whose operand a register
/// accumulator cannot step (a gathered one) is contracted.
///
/// # Guarantees
///
/// - Its block is private, set once by [`from_block`](Self::from_block).
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneWindowMatmulMicrokernel {
    /// The software matmul each unit's window accumulates under.
    #[cube(comptime)]
    block: SoftwareMatmul,
}

impl PlaneWindowMatmulMicrokernel {
    /// The window whose units accumulate under `block`.
    ///
    /// # Assumptions
    ///
    /// - `block` is the unit block a plane's partitioning cuts the output into.
    ///
    /// # Guarantees
    ///
    /// - Its task method contracts each unit's block under `block`.
    pub fn from_block(block: SoftwareMatmul) -> Self {
        Self { block }
    }
}

#[cube]
impl PlaneWindowMatmulMicrokernel {
    /// `out = a · b` over each unit's block of `plane` (`plane_window_microkernel`). Run by one
    /// plane, each unit on its own block; it reads `a` and `b`, writes `out`, and issues no
    /// barrier.
    ///
    /// # Assumptions
    ///
    /// - `plane` is one plane's region of a partitioning whose units cover `out`, `a` and `b`.
    ///
    /// # Guarantees
    ///
    /// - Each unit's block of `out` holds `a · b`, whatever it held; `a` and `b` are only read.
    pub fn matmul(&self, plane: Region, a: &Tile, b: &Tile, out: &Tile) {
        plane_window_microkernel(plane, a, b, out, self.block)
    }
}
