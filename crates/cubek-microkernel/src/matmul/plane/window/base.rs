use super::microkernel::{plane_window_microkernel, plane_window_runs_microkernel};
use super::runs::LhsRuns;
use cubecl::tile::{Region, SoftwareMatmul, Tile};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};

/// Each unit of a plane writing `out = a · b` over its block, whatever the cell held, as a memory
/// window or through a sum held in registers over the runs of a lhs. Either walks every contracted
/// axis itself, the way a block with a gathered operand is contracted.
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
    pub fn matmul(&self, plane: &Region, a: &Tile, b: &Tile, out: &Tile) {
        plane_window_microkernel(plane, a, b, out, self.block)
    }

    /// `out = Σ a · b` over each unit's block of `plane`, summed over the runs of `a`
    /// (`plane_window_runs_microkernel`), the sum held at `EA`. Run by one plane, each unit on its
    /// own block; it reads `a` and `b`, writes `out`, and issues no barrier.
    ///
    /// # Assumptions
    ///
    /// - `plane` is one plane's region of a partitioning whose units cover `out`, `a` and `b`,
    ///   each block held whole: no level splits a contracted dimension among units, planes or
    ///   cubes.
    /// - Each step contracts one value where `a` or `b` is gathered or computed.
    /// - `b`'s lines and `out`'s are one width where a step contracts one value.
    /// - `a` and `b` carry no scales, and `out` replaces its cells.
    /// - Every run of `a` has the first's Space and line width.
    ///
    /// # Guarantees
    ///
    /// - Each unit's block of `out` holds the runs' products summed, whatever it held; `a` and `b`
    ///   are only read.
    pub fn matmul_runs<EA: Float>(&self, plane: &Region, a: &LhsRuns, b: &Tile, out: &Tile) {
        plane_window_runs_microkernel::<EA>(plane, a, b, out, self.block)
    }
}
