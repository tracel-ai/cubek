//! Shared device helpers for serving reduction inputs, top-`k` counts, bias epilogues, and
//! hypercube split coordinates across scope composition kernels.

use cubecl::tile::launch::TileOperand;
use cubecl::tile::{Dimension, Partitioning, Region, Tile};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::matmul::{BiasEpilogue, ContractEpilogue};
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

/// Resolves the runtime top-`k` count from an optional scalar or the output tile's flat length.
#[cube]
pub fn resolve_top_k<Out: Numeric>(o_cube: &Tile, runtime_k: ComptimeOption<u32>) -> u32 {
    if comptime!(runtime_k.is_some()) {
        runtime_k.unwrap()
    } else {
        o_cube.flat::<Out, Const<1>>().shape() as u32
    }
}

/// Serves an optional contraction bias [`Tile`] when `epilogue` requests `BiasAdd`.
#[cube]
pub fn serve_bias_tile<EO: Float>(
    operands: &KernelOperands,
    partitioning: &Partitioning,
    #[comptime] epilogue: ContractEpilogue,
    #[comptime] bias_dims: Vec<Dimension>,
) -> ComptimeOption<Tile> {
    match epilogue {
        ContractEpilogue::BiasAdd { dim } => {
            let epilogue = comptime!(BiasEpilogue::new(dim));
            ComptimeOption::new_Some(epilogue.runtime().bias_tile::<EO>(
                operands.input2_tensor(),
                partitioning,
                bias_dims,
            ))
        }
        ContractEpilogue::None => ComptimeOption::new_None(),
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
