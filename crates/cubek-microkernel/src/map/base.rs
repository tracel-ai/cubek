//! Shared pointwise map engine over a [`Region`] parameterized by lane offset and stride.

use cubecl::tile::{Dimension, Region, Space, Tile};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_std::expr::{ExprInput, ExprNode, ExprTree};

use crate::map::eval::eval_expr_f32;

/// Compute row-major strides for every dimension of `space`.
pub(crate) fn row_major_strides(space: &Space) -> Vec<usize> {
    let rank = space.rank();
    let mut strides = vec![1usize; rank];
    let mut acc = 1usize;
    for i in (0..rank).rev() {
        strides[i] = acc;
        acc = acc.saturating_mul(space.extent(space.dimension_at(i)).max(1));
    }
    strides
}

/// Extract runtime `lane` from a `Vector<E, W>` using unrolled branchless `select`s.
#[cube]
pub(crate) fn extract_lane<E: Numeric, W: Size>(vec: Vector<E, W>, lane: usize) -> E {
    let mut out = vec.extract(0usize);
    #[unroll]
    for i in 1..W::value() {
        out = select(lane == i, vec.extract(i), out);
    }
    out
}

/// Write `val` at runtime `lane` of `vec` using unrolled branchless `select`s.
#[cube]
pub(crate) fn insert_lane<E: Numeric, W: Size>(
    mut vec: Vector<E, W>,
    lane: usize,
    val: E,
) -> Vector<E, W> {
    #[unroll]
    for i in 0..W::value() {
        let cur = vec.extract(i);
        vec.insert(i, select(lane == i, val, cur));
    }
    vec
}

/// Returns whether `expr` reads `ExprNode::Input(ExprInput(index))` directly (not only through
/// `ExprNode::Restrict`).
fn expr_uses_direct_input(expr: &ExprTree, index: usize) -> bool {
    expr.nodes
        .iter()
        .any(|node| matches!(node, ExprNode::Input(ExprInput(i)) if usize::from(*i) == index))
}

/// Read one `f32` value from `tile` corresponding to flat element `out_elem_idx` in `out_space`.
#[allow(
    clippy::needless_range_loop,
    reason = "cube #[unroll] loops require integer range iteration"
)]
#[cube]
fn read_projected_f32(
    tile: &Tile,
    out_elem_idx: usize,
    #[comptime] out_space: Space,
) -> f32 {
    let define!(InElem) = tile.element();
    let size!(InW) = tile.vector_size();
    let in_space = tile.space();

    let in_elem_idx = if comptime!(in_space == out_space) {
        out_elem_idx
    } else {
        let out_strides = comptime!(row_major_strides(&out_space));
        let in_strides = comptime!(row_major_strides(&in_space));
        let in_rank = comptime!(in_space.rank());
        let mut flat = 0usize;
        #[unroll]
        for i in 0..in_rank {
            let dim = comptime!(in_space.dimension_at(i));
            let in_stride = comptime!(in_strides[i]);
            let in_ext = comptime!(in_space.extent(dim));
            let out_pos = comptime!(
                (0..out_space.rank()).find(|&k| out_space.dimension_at(k) == dim)
            );
            if comptime!(out_pos.is_some()) {
                let k = comptime!(out_pos.unwrap());
                let out_stride = comptime!(out_strides[k]);
                let out_ext = comptime!(out_space.extent(dim));
                let coord = (out_elem_idx / out_stride) % out_ext;
                let clamped = select(in_ext <= 1usize, 0usize, coord);
                flat += clamped * in_stride;
            }
        }
        flat
    };

    let view = tile.flat::<InElem, InW>();
    let line_idx = in_elem_idx / InW::value();
    let lane = in_elem_idx % InW::value();
    f32::cast_from(extract_lane::<InElem, InW>(view.read(line_idx), lane))
}

/// Read one full line of `OutW` `f32` values from `tile` at `line`, taking the single coalesced
/// vector read when `tile` matches `out_space` and `OutW`, or projecting elementwise otherwise.
#[cube]
fn read_line_f32<OutW: Size>(
    tile: &Tile,
    line: usize,
    #[comptime] out_space: Space,
) -> Vector<f32, OutW> {
    let define!(InElem) = tile.element();
    let size!(InW) = tile.vector_size();
    let in_space = tile.space();

    let in_w = InW::value();
    let out_w = OutW::value();
    if comptime!(in_space == out_space && in_w == out_w) {
        let raw = tile.flat::<InElem, OutW>().read(line);
        let mut out = Vector::<f32, OutW>::empty();
        #[unroll]
        for lane in 0..OutW::value() {
            out.insert(lane, f32::cast_from(raw.extract(lane)));
        }
        out
    } else {
        let mut out = Vector::<f32, OutW>::empty();
        #[unroll]
        for lane in 0..OutW::value() {
            let elem_idx = line * OutW::value() + lane;
            out.insert(
                lane,
                read_projected_f32(tile, elem_idx, comptime!(out_space.clone())),
            );
        }
        out
    }
}

/// Compute the global coordinate along `dim` for flat local index `out_elem_idx` inside `region`.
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
        let k = comptime!(out_pos.unwrap());
        let stride = comptime!(out_strides[k]);
        let ext = comptime!(out_space.extent(dim));
        let local = (out_elem_idx / stride) % ext;
        f32::cast_from(region.origin(dim) + local)
    } else {
        f32::cast_from(region.origin(dim))
    }
}

/// Evaluate `expr` over every line of `out` owned by lanes starting at `start` with `stride`.
#[allow(
    clippy::needless_range_loop,
    reason = "cube #[unroll] loops require integer range iteration"
)]
#[cube]
pub(crate) fn map_strided(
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

    // Pre-resolve any `ExprNode::Restrict` sub-tiles once outside the loop.
    let mut restricted_tiles = Sequence::<Tile>::new();
    let node_count = comptime!(expr.nodes.len());
    #[unroll]
    for idx in 0..node_count {
        let node = comptime!(expr.nodes[idx].clone());
        if let ExprNode::Restrict {
            input,
            dimension,
            index,
        } = comptime!(node)
        {
            let tile = inputs.index(comptime!(usize::from(input.0)));
            restricted_tiles.push(tile.restricted(dimension, comptime!(index as usize)));
        }
    }

    let input_count = inputs.len();
    let restricted_count = restricted_tiles.len();

    let mut out_view = out.flat_mut::<OutElem, OutW>();
    let mut line = start;
    while line < total_lines {
        // Hoist coalesced vector reads outside the per-lane evaluation loop.
        let mut input_lines = Sequence::<Vector<f32, OutW>>::new();
        #[unroll]
        for i in 0..input_count {
            if comptime!(expr_uses_direct_input(&expr, i)) {
                input_lines.push(read_line_f32::<OutW>(
                    inputs.index(i),
                    line,
                    comptime!(out_space.clone()),
                ));
            } else {
                input_lines.push(Vector::<f32, OutW>::empty());
            }
        }
        let mut restricted_lines = Sequence::<Vector<f32, OutW>>::new();
        #[unroll]
        for r in 0..restricted_count {
            restricted_lines.push(read_line_f32::<OutW>(
                restricted_tiles.index(r),
                line,
                comptime!(out_space.clone()),
            ));
        }

        let mut out_vec = Vector::<OutElem, OutW>::empty();
        #[unroll]
        for lane in 0..OutW::value() {
            let elem_idx = line * OutW::value() + lane;
            let mut in_vals = Sequence::<f32>::new();
            #[unroll]
            for i in 0..input_count {
                in_vals.push(input_lines.index(i).extract(lane));
            }
            let mut res_vals = Sequence::<f32>::new();
            #[unroll]
            for r in 0..restricted_count {
                res_vals.push(restricted_lines.index(r).extract(lane));
            }
            let mut coord_vals = Sequence::<f32>::new();
            #[unroll]
            for idx in 0..node_count {
                let node = comptime!(expr.nodes[idx].clone());
                if let ExprNode::Coord(dim) = comptime!(node) {
                    coord_vals.push(coord_along_f32(
                        region,
                        elem_idx,
                        comptime!(out_space.clone()),
                        dim,
                    ));
                }
            }
            let result = eval_expr_f32(
                comptime!(expr.clone()),
                &in_vals,
                &res_vals,
                &coord_vals,
                scalars,
            );
            out_vec.insert(lane, OutElem::cast_from(result));
        }
        out_view.write(line, out_vec);
        line += stride;
    }
}
