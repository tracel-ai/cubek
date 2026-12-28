use crate::map::{MAX_MAP_INPUT_COUNT, MapProgram};
use cubecl::tile::{Dimension, Tile};
use cubecl::{self as cubecl, CubeType, cube, prelude::*};

/// Origin and logical extents of one cube's output box inside a `[row_count, col_count]` matrix:
/// the box of `box_row_count` by `box_col_count` cells placed at `(row_origin, col_origin)`.
#[derive(CubeType, Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[expand(derive(Clone))]
pub struct RegionBoxBounds {
    /// First logical row covered by this cube's box.
    pub row_origin: usize,
    /// First logical column covered by this cube's box.
    pub col_origin: usize,
    /// Logical row count of the full output matrix.
    pub row_count: usize,
    /// Logical column count of the full output matrix.
    pub col_count: usize,
    /// Number of rows spanned by this cube's box.
    #[cube(comptime)]
    pub box_row_count: usize,
    /// Number of columns spanned by this cube's box.
    #[cube(comptime)]
    pub box_col_count: usize,
}

/// Builds the active view tiles for `program` from region input slots `(in0, in1, in2, in3)`,
/// applying each [`MapInputView`](crate::map::MapInputView)'s optional role restriction.
///
/// # Assumptions
///
/// - `program.input_count` lies in `1..=MAX_MAP_INPUT_COUNT`.
/// - Every active `program.inputs[i].operand_index` addresses a present input slot (`0` for `in0`,
///   `1..=3` for `in1..in3`).
///
/// # Guarantees
///
/// - Returns a sequence of `program.input_count` tiles, entry `i` matching `program.inputs[i]`.
#[cube]
pub fn build_region_views(
    in0: &Tile,
    in1: &ComptimeOption<Tile>,
    in2: &ComptimeOption<Tile>,
    in3: &ComptimeOption<Tile>,
    #[comptime] program: MapProgram,
) -> Sequence<Tile> {
    comptime!(assert!(
        program.input_count >= 1 && program.input_count <= MAX_MAP_INPUT_COUNT,
        "build_region_views: MapProgram input_count ({}) must lie in 1..={MAX_MAP_INPUT_COUNT}",
        program.input_count,
    ));
    let mut views = Sequence::<Tile>::new();
    #[allow(
        clippy::needless_range_loop,
        reason = "CubeCL #[unroll] loops require an integer range"
    )]
    #[unroll]
    for input_idx in 0..program.input_count {
        let spec = comptime!(program.inputs[input_idx]);
        let tile = select_region_input(in0, in1, in2, in3, spec.operand_index);
        views.push(restrict_if_present(&tile, spec.restricted_dim));
    }
    views
}

#[cube]
fn select_region_input(
    in0: &Tile,
    in1: &ComptimeOption<Tile>,
    in2: &ComptimeOption<Tile>,
    in3: &ComptimeOption<Tile>,
    #[comptime] operand_index: u8,
) -> Tile {
    comptime!(assert!(
        (operand_index as usize) < MAX_MAP_INPUT_COUNT,
        "select_region_input: operand_index ({operand_index}) must be < {MAX_MAP_INPUT_COUNT}",
    ));
    match operand_index {
        0 => in0.clone(),
        1 => unwrap_region_input(in1),
        2 => unwrap_region_input(in2),
        _ => unwrap_region_input(in3),
    }
}

#[cube]
fn unwrap_region_input(tile: &ComptimeOption<Tile>) -> Tile {
    tile.as_ref()
        .unwrap_or_else(|| comptime!(panic!("MapProgram referenced an absent input tile operand")))
        .clone()
}

#[cube]
fn restrict_if_present(tile: &Tile, #[comptime] restricted: Option<(Dimension, usize)>) -> Tile {
    match restricted {
        Some((dim, index)) => tile.restricted(dim, index),
        None => tile.clone(),
    }
}
