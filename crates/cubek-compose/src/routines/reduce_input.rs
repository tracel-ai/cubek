//! Shared device helpers for serving reduction inputs, top-`k` counts, bias epilogues, and
//! hypercube split coordinates across scope composition kernels.

use cubecl::tile::launch::TileOperand;
use cubecl::tile::{Dimension, Partitioning, Region, Tile};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::matmul::{BiasEpilogue, ContractEpilogue};
use cubek_microkernel::reduce::{BATCH, REDUCED, ReduceWorkItem};
use cubek_microkernel::row_reduce::{RowReduceAuxTiles, RowReduceProgram};

use crate::launch::operands::KernelOperands;

/// Serves `(primary, input1, aux)` tiles for a fused row-reduction program from positional
/// `(in0, in1?, ..., in5?)` operand slots, keeping 1-input + 1-aux launches inline with zero extra
/// operand allocation.
///
/// # Assumptions
///
/// - Contiguous tile-tensor slots `0..program.tile_input_count()` are `ComptimeOption::Some`.
#[cube]
pub fn row_reduce_inputs(
    operands: &KernelOperands,
    partitioning: &Partitioning,
    #[comptime] program: RowReduceProgram,
) -> (Tile, ComptimeOption<Tile>, RowReduceAuxTiles) {
    let primary = operands.input0_tile(partitioning);
    let input1 = optional_second_input(operands, partitioning, program.has_second_input);
    let aux_base = comptime!(1usize + usize::from(program.has_second_input));
    let aux = RowReduceAuxTiles {
        aux0: optional_slot_tile(
            operands,
            partitioning,
            aux_base,
            0 < program.aux_input_count,
        ),
        aux1: optional_slot_tile(
            operands,
            partitioning,
            aux_base + 1,
            1 < program.aux_input_count,
        ),
        aux2: optional_slot_tile(
            operands,
            partitioning,
            aux_base + 2,
            2 < program.aux_input_count,
        ),
        aux3: optional_slot_tile(
            operands,
            partitioning,
            aux_base + 3,
            3 < program.aux_input_count,
        ),
    };
    (primary, input1, aux)
}

#[cube]
fn optional_second_input(
    operands: &KernelOperands,
    partitioning: &Partitioning,
    #[comptime] has_second_input: bool,
) -> ComptimeOption<Tile> {
    if has_second_input {
        ComptimeOption::new_Some(operands.input1_tile(partitioning))
    } else {
        ComptimeOption::new_None()
    }
}

#[cube]
fn optional_slot_tile(
    operands: &KernelOperands,
    partitioning: &Partitioning,
    #[comptime] slot: usize,
    #[comptime] present: bool,
) -> ComptimeOption<Tile> {
    if present {
        ComptimeOption::new_Some(tile_at_slot(operands, partitioning, slot))
    } else {
        ComptimeOption::new_None()
    }
}

#[cube]
fn tile_at_slot(
    operands: &KernelOperands,
    partitioning: &Partitioning,
    #[comptime] slot: usize,
) -> Tile {
    match slot {
        0usize => operands.input0_tile(partitioning),
        1usize => operands.input1_tile(partitioning),
        2usize => operands.input2_tile(partitioning),
        3usize => operands.input3_tile(partitioning),
        4usize => operands.input4_tile(partitioning),
        _ => operands.input5_tile(partitioning),
    }
}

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
