//! Shared device helpers for serving reduction inputs and hypercube split coordinates across
//! scope composition kernels.

use cubecl::tile::launch::TileOperand;
use cubecl::tile::{Partitioning, Region, Tile};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::reduce::{BATCH, REDUCED, ReduceWorkItem};

use crate::launch::operands::KernelOperands;

/// Serves the primary reduction input tile from `unbound_in` when present, or `operands.in0`
/// otherwise.
#[cube]
pub fn serve_reduce_input<In: Numeric, I: TileOperand>(
    operands: &KernelOperands,
    unbound_in: &ComptimeOption<I::Arg>,
    partitioning: &Partitioning,
) -> Tile {
    if comptime!(unbound_in.is_some()) {
        I::tile::<In>(unbound_in.as_ref().unwrap(), partitioning)
    } else {
        operands.input0_tile(partitioning)
    }
}

/// Where a cube sits along its split reduction row: its counter index, its part index, and its
/// part's first line offset in the row.
#[derive(CubeType)]
pub struct SplitPlace {
    /// Arrival-counter index shared by every cube reducing the same box of rows.
    pub counter: usize,
    /// Part index of this cube along the reduced dimension.
    pub part: usize,
    /// First vectorized line index of this part along the reduced dimension.
    pub first_line: usize,
}

/// Computes the [`SplitPlace`] of `cube` for a split reduction over `item` at vector width `N`.
#[cube]
pub fn split_place<N: Size>(cube: &Region, #[comptime] item: ReduceWorkItem) -> SplitPlace {
    let width = N::value();
    let row_lanes = comptime!(item.row_lanes_at_lane_count(width));
    SplitPlace {
        counter: cube.coord(BATCH),
        part: cube.coord(REDUCED),
        first_line: cube.origin(REDUCED) / row_lanes,
    }
}
