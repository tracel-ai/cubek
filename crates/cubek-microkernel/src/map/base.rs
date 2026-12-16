//! Shared pointwise map engine over a [`Region`] parameterized by lane offset and stride.

use cubecl::tile::{Dimension, Region, Space, Tile};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_std::expr::{ExprInput, ExprNode, ExprTree};

use crate::indexing::{extract_lane, project_base_offset, row_major_strides};
use crate::map::eval::eval_expr_f32;

fn expr_uses_direct_input(expr: &ExprTree, index: usize) -> bool {
    expr.nodes
        .iter()
        .any(|node| matches!(node, ExprNode::Input(ExprInput(i)) if usize::from(*i) == index))
}

#[cube]
fn read_projected_f32(tile: &Tile, out_elem_idx: usize, #[comptime] out_space: Space) -> f32 {
    let define!(InElem) = tile.element();
    let size!(InW) = tile.vector_size();
    let in_space = tile.space();
    let in_elem_idx = projected_flat_index(out_elem_idx, out_space, in_space);
    let view = tile.flat::<InElem, InW>();
    f32::cast_from(extract_lane::<InElem, InW>(
        view.read(in_elem_idx / InW::value()),
        in_elem_idx % InW::value(),
    ))
}

#[cube]
fn projected_flat_index(
    out_elem_idx: usize,
    #[comptime] out_space: Space,
    #[comptime] in_space: Space,
) -> usize {
    if comptime!(in_space == out_space) {
        out_elem_idx
    } else {
        project_base_offset(out_elem_idx, out_space, in_space)
    }
}

fn shares_innermost_contiguous_dim(in_space: &Space, out_space: &Space, width: usize) -> bool {
    if in_space.rank() == 0 || out_space.rank() == 0 {
        return false;
    }
    let in_inner = in_space.dimension_at(in_space.rank() - 1);
    let out_inner = out_space.dimension_at(out_space.rank() - 1);
    in_inner == out_inner
        && in_space.extent(in_inner) == out_space.extent(out_inner)
        && out_space.extent(out_inner).is_multiple_of(width)
}

fn is_constant_along_innermost_dim(in_space: &Space, out_space: &Space, width: usize) -> bool {
    if out_space.rank() == 0 {
        return false;
    }
    let out_inner = out_space.dimension_at(out_space.rank() - 1);
    let constant_in_inner = !in_space.contains(out_inner) || in_space.extent(out_inner) <= 1;
    constant_in_inner && out_space.extent(out_inner).is_multiple_of(width)
}

#[cube]
fn read_line_f32<OutW: Size>(
    tile: &Tile,
    line: usize,
    #[comptime] out_space: Space,
    #[comptime] total_cells: usize,
) -> Vector<f32, OutW> {
    let size!(InW) = tile.vector_size();
    let in_space = tile.space();
    let in_w = InW::value();
    let out_w = OutW::value();
    if comptime!(in_space == out_space && in_w == out_w) {
        read_line_direct::<OutW>(tile, line)
    } else if comptime!(
        in_w == out_w && shares_innermost_contiguous_dim(&in_space, &out_space, out_w)
    ) {
        let in_elem = project_base_offset(line * out_w, out_space, in_space);
        read_line_direct::<OutW>(tile, in_elem / out_w)
    } else if comptime!(is_constant_along_innermost_dim(&in_space, &out_space, out_w)) {
        let val = read_projected_f32(tile, line * out_w, out_space);
        Vector::<f32, OutW>::new(val)
    } else {
        read_line_projected::<OutW>(tile, line, out_space, total_cells)
    }
}

#[cube]
fn read_line_direct<OutW: Size>(tile: &Tile, line: usize) -> Vector<f32, OutW> {
    let define!(InElem) = tile.element();
    let raw = tile.flat::<InElem, OutW>().read(line);
    let mut out = Vector::<f32, OutW>::empty();
    #[unroll]
    for lane in 0..OutW::value() {
        out.insert(lane, f32::cast_from(raw.extract(lane)));
    }
    out
}

#[cube]
fn read_line_projected<OutW: Size>(
    tile: &Tile,
    line: usize,
    #[comptime] out_space: Space,
    #[comptime] total_cells: usize,
) -> Vector<f32, OutW> {
    let mut out = Vector::<f32, OutW>::empty();
    #[unroll]
    for lane in 0..OutW::value() {
        let elem_idx = line * OutW::value() + lane;
        let safe_idx = select(elem_idx < total_cells, elem_idx, 0usize);
        out.insert(
            lane,
            read_projected_f32(tile, safe_idx, comptime!(out_space.clone())),
        );
    }
    out
}

#[cube]
fn coord_along_f32(
    region: &Region,
    out_elem_idx: usize,
    #[comptime] out_space: Space,
    #[comptime] dim: Dimension,
) -> f32 {
    let out_strides = comptime!(row_major_strides(&out_space));
    let out_pos = comptime!((0..out_space.rank()).find(|&k| out_space.dimension_at(k) == dim));
    if comptime!(out_pos.is_some()) {
        coord_in_space(
            region,
            out_elem_idx,
            dim,
            comptime!(out_strides[out_pos.unwrap()]),
            comptime!(out_space.extent(dim)),
        )
    } else {
        f32::cast_from(region.origin(dim))
    }
}

#[cube]
fn coord_in_space(
    region: &Region,
    out_elem_idx: usize,
    #[comptime] dim: Dimension,
    #[comptime] stride: usize,
    #[comptime] extent: usize,
) -> f32 {
    let local = (out_elem_idx / stride) % extent;
    f32::cast_from(region.origin(dim) + local)
}

#[allow(
    clippy::needless_range_loop,
    reason = "cube #[unroll] loops require integer range iteration"
)]
#[cube]
fn collect_restricted_tiles(inputs: &Sequence<Tile>, #[comptime] expr: ExprTree) -> Sequence<Tile> {
    let mut restricted_tiles = Sequence::<Tile>::new();
    let node_count = comptime!(expr.nodes.len());
    #[unroll]
    for idx in 0..node_count {
        let node = comptime!(expr.nodes[idx].clone());
        push_if_restricted(inputs, node, &mut restricted_tiles);
    }
    restricted_tiles
}

#[cube]
fn push_if_restricted(
    inputs: &Sequence<Tile>,
    #[comptime] node: ExprNode,
    out: &mut Sequence<Tile>,
) {
    if let ExprNode::Restrict {
        input,
        dimension,
        index,
    } = comptime!(node)
    {
        let tile = inputs.index(comptime!(usize::from(input.0)));
        out.push(tile.restricted(dimension, comptime!(index as usize)));
    }
}

#[cube]
fn read_input_line_or_empty<OutW: Size>(
    tile: &Tile,
    line: usize,
    #[comptime] out_space: Space,
    #[comptime] total_cells: usize,
    #[comptime] used: bool,
) -> Vector<f32, OutW> {
    if comptime!(used) {
        read_line_f32::<OutW>(tile, line, out_space, total_cells)
    } else {
        Vector::<f32, OutW>::empty()
    }
}

#[allow(
    clippy::needless_range_loop,
    reason = "cube #[unroll] loops require integer range iteration"
)]
#[cube]
fn collect_coord_vals(
    region: &Region,
    elem_idx: usize,
    #[comptime] out_space: Space,
    #[comptime] expr: ExprTree,
) -> Sequence<f32> {
    let mut coord_vals = Sequence::<f32>::new();
    let node_count = comptime!(expr.nodes.len());
    #[unroll]
    for idx in 0..node_count {
        let node = comptime!(expr.nodes[idx].clone());
        push_if_coord(
            region,
            elem_idx,
            comptime!(out_space.clone()),
            node,
            &mut coord_vals,
        );
    }
    coord_vals
}

#[cube]
fn push_if_coord(
    region: &Region,
    elem_idx: usize,
    #[comptime] out_space: Space,
    #[comptime] node: ExprNode,
    out: &mut Sequence<f32>,
) {
    if let ExprNode::Coord(dim) = comptime!(node) {
        out.push(coord_along_f32(region, elem_idx, out_space, dim));
    }
}

#[cube]
fn eval_lane_into_vec<OutElem: Numeric, OutW: Size>(
    region: &Region,
    input_lines: &Sequence<Vector<f32, OutW>>,
    restricted_lines: &Sequence<Vector<f32, OutW>>,
    scalars: &Sequence<f32>,
    out_vec: &mut Vector<OutElem, OutW>,
    #[comptime] lane: usize,
    elem_idx: usize,
    #[comptime] out_space: Space,
    #[comptime] total_cells: usize,
    #[comptime] expr: ExprTree,
) {
    if elem_idx < total_cells {
        let mut in_vals = Sequence::<f32>::new();
        #[unroll]
        for i in 0..input_lines.len() {
            in_vals.push(input_lines.index(i).extract(lane));
        }
        let mut res_vals = Sequence::<f32>::new();
        #[unroll]
        for r in 0..restricted_lines.len() {
            res_vals.push(restricted_lines.index(r).extract(lane));
        }
        let coord_vals = collect_coord_vals(region, elem_idx, out_space, comptime!(expr.clone()));
        let result = eval_expr_f32(expr, &in_vals, &res_vals, &coord_vals, scalars);
        out_vec.insert(lane, OutElem::cast_from(result));
    }
}

/// Evaluate `expr` over every line of `out` owned by lanes starting at `start` with `stride`.
#[cube]
pub fn map_strided(
    region: &Region,
    inputs: &Sequence<Tile>,
    scalars: &Sequence<f32>,
    out: &mut Tile,
    #[comptime] expr: ExprTree,
    start: usize,
    stride: usize,
) {
    let define!(OutElem) = out.element();
    let size!(OutW) = out.vector_size();
    let out_space = out.space();
    let total_cells = comptime!(out_space.cells());
    let out_w = OutW::value();
    let total_lines = comptime!(total_cells.div_ceil(out_w));
    let restricted_tiles = collect_restricted_tiles(inputs, comptime!(expr.clone()));

    let mut out_view = out.flat_mut::<OutElem, OutW>();
    let mut line = start;
    while line < total_lines {
        let mut input_lines = Sequence::<Vector<f32, OutW>>::new();
        #[unroll]
        for i in 0..inputs.len() {
            input_lines.push(read_input_line_or_empty::<OutW>(
                inputs.index(i),
                line,
                comptime!(out_space.clone()),
                total_cells,
                comptime!(expr_uses_direct_input(&expr, i)),
            ));
        }
        let mut restricted_lines = Sequence::<Vector<f32, OutW>>::new();
        #[unroll]
        for r in 0..restricted_tiles.len() {
            restricted_lines.push(read_line_f32::<OutW>(
                restricted_tiles.index(r),
                line,
                comptime!(out_space.clone()),
                total_cells,
            ));
        }
        let mut out_vec = Vector::<OutElem, OutW>::empty();
        #[unroll]
        for lane in 0..OutW::value() {
            let elem_idx = line * OutW::value() + lane;
            eval_lane_into_vec::<OutElem, OutW>(
                region,
                &input_lines,
                &restricted_lines,
                scalars,
                &mut out_vec,
                lane,
                elem_idx,
                comptime!(out_space.clone()),
                total_cells,
                comptime!(expr.clone()),
            );
        }
        out_view.write(line, out_vec);
        line += stride;
    }
}
