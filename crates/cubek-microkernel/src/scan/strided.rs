//! Shared strided prefix scan engine over a [`Tile`].

use cubecl::tile::{Dimension, Monoid, Space, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

use crate::indexing::{extract_lane, insert_lane, monoid_combine_f32, monoid_identity_f32};

/// Compute `(outer_count, dim_extent, inner_stride)` for scanning `space` along `dim`.
fn scan_geometry(space: &Space, dim: Dimension) -> (usize, usize, usize) {
    let rank = space.rank();
    let pos = (0..rank)
        .find(|&i| space.dimension_at(i) == dim)
        .expect("scan dimension must belong to tile space");
    let dim_ext = space.extent(dim).max(1);
    let mut inner_stride = 1usize;
    for i in (pos + 1)..rank {
        inner_stride *= space.extent(space.dimension_at(i)).max(1);
    }
    let outer_count = (space.cells() / (dim_ext * inner_stride).max(1)).max(1);
    (outer_count, dim_ext, inner_stride.max(1))
}

#[cube]
fn write_scan_elem<OutElem: Numeric, OutW: Size>(out: &mut Tile, elem: usize, val: f32) {
    let mut out_view = out.flat_mut::<OutElem, OutW>();
    let out_line = elem / OutW::value();
    let out_lane = elem % OutW::value();
    let out_w = OutW::value();
    if comptime!(out_w == 1) {
        let mut vec = Vector::<OutElem, OutW>::empty();
        vec.insert(0usize, OutElem::cast_from(val));
        out_view.write(out_line, vec);
    } else {
        let vec = out_view.read(out_line);
        let updated = insert_lane::<OutElem, OutW>(vec, out_lane, OutElem::cast_from(val));
        out_view.write(out_line, updated);
    }
}

#[cube]
fn scan_step_value(acc: f32, next: f32, #[comptime] inclusive: bool) -> f32 {
    if comptime!(inclusive) {
        next
    } else {
        acc
    }
}

/// Prefix scan along `dim`, distributing independent `(outer, inner)` slices across `(start, stride)`.
#[cube]
pub fn scan_strided(
    input: &Tile,
    out: &mut Tile,
    #[comptime] dim: Dimension,
    #[comptime] monoid: Monoid,
    #[comptime] inclusive: bool,
    start: usize,
    stride: usize,
) {
    let define!(InElem) = input.element();
    let define!(OutElem) = out.element();
    let size!(InW) = input.vector_size();
    let size!(OutW) = out.vector_size();

    let in_space = input.space();
    let (outer_count, dim_ext, inner_stride) = comptime!(scan_geometry(&in_space, dim));
    let total_slices = comptime!(outer_count * inner_stride);

    let in_view = input.flat::<InElem, InW>();

    let mut slice = start;
    while slice < total_slices {
        let outer = slice / inner_stride;
        let inner = slice % inner_stride;
        let mut acc = monoid_identity_f32(monoid);
        for index in 0..dim_ext {
            let elem = outer * dim_ext * inner_stride + index * inner_stride + inner;
            let x = f32::cast_from(extract_lane::<InElem, InW>(
                in_view.read(elem / InW::value()),
                elem % InW::value(),
            ));
            let next = monoid_combine_f32(monoid, acc, x);
            let write_val = scan_step_value(acc, next, inclusive);
            write_scan_elem::<OutElem, OutW>(out, elem, write_val);
            acc = next;
        }
        slice += stride;
    }
}
