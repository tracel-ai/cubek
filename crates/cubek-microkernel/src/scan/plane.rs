//! Plane-scope prefix scan microkernel distributing independent slices across lanes of the plane.

use cubecl::tile::{Dimension, Monoid, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

use crate::map::base::{extract_lane, insert_lane};
use crate::scan::{monoid_combine_f32, monoid_identity_f32, scan_geometry};

/// Compute an inclusive or exclusive prefix scan of `input` along `dim` into `out`, distributing
/// independent slices across lanes of the plane.
#[cube]
pub fn plane_scan_microkernel(
    input: &Tile,
    out: &mut Tile,
    #[comptime] dim: Dimension,
    #[comptime] monoid: Monoid,
    #[comptime] inclusive: bool,
) {
    let define!(InElem) = input.element();
    let define!(OutElem) = out.element();
    let size!(InW) = input.vector_size();
    let size!(OutW) = out.vector_size();
    let in_space = input.space();
    let (outer_count, dim_ext, inner_stride) = comptime!(scan_geometry(&in_space, dim));
    let total_slices = comptime!(outer_count * inner_stride);

    let in_view = input.flat::<InElem, InW>();
    let mut out_view = out.flat_mut::<OutElem, OutW>();

    let mut slice = UNIT_POS_PLANE as usize;
    while slice < total_slices {
        let outer = slice / inner_stride;
        let inner = slice % inner_stride;
        let base = outer * dim_ext * inner_stride + inner;
        let mut acc = monoid_identity_f32(monoid);
        for step in 0..dim_ext {
            let elem = base + step * inner_stride;
            let x = f32::cast_from(extract_lane::<InElem, InW>(
                in_view.read(elem / InW::value()),
                elem % InW::value(),
            ));
            let next = monoid_combine_f32(monoid, acc, x);
            let written = if comptime!(inclusive) { next } else { acc };
            let out_line = elem / OutW::value();
            let out_lane = elem % OutW::value();
            let out_w = OutW::value();
            let vec = if comptime!(out_w == 1) {
                Vector::<OutElem, OutW>::empty()
            } else {
                out_view.read(out_line)
            };
            out_view.write(
                out_line,
                insert_lane::<OutElem, OutW>(vec, out_lane, OutElem::cast_from(written)),
            );
            acc = next;
        }
        slice += PLANE_DIM as usize;
    }
}
