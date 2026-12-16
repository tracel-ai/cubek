//! Hypercube-scope atomic scatter microkernel pushing values across cubes.

use cubecl::tile::{Monoid, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

use crate::map::base::{extract_lane, insert_lane};
use crate::scan::monoid_combine_f32;

/// Scatter each element of `input` into `out` at the flat index given by `index`, distributing
/// source elements across units of the cube.
#[cube]
pub fn hypercube_atomic_scatter_microkernel(
    input: &Tile,
    index: &Tile,
    out: &mut Tile,
    #[comptime] monoid: Monoid,
) {
    let define!(InElem) = input.element();
    let define!(IdxElem) = index.element();
    let define!(OutElem) = out.element();
    let size!(InW) = input.vector_size();
    let size!(IdxW) = index.vector_size();
    let size!(OutW) = out.vector_size();

    let in_space = input.space();
    let out_space = out.space();
    let in_cells = comptime!(in_space.cells());
    let out_cells = comptime!(out_space.cells());
    let in_view = input.flat::<InElem, InW>();
    let idx_view = index.flat::<IdxElem, IdxW>();
    let mut out_view = out.flat_mut::<OutElem, OutW>();

    let mut i = UNIT_POS as usize;
    while i < in_cells {
        let val = f32::cast_from(extract_lane::<InElem, InW>(
            in_view.read(i / InW::value()),
            i % InW::value(),
        ));
        let dst_idx = usize::cast_from(extract_lane::<IdxElem, IdxW>(
            idx_view.read(i / IdxW::value()),
            i % IdxW::value(),
        ));
        if dst_idx < out_cells {
            let line = dst_idx / OutW::value();
            let lane = dst_idx % OutW::value();
            let vec = out_view.read(line);
            let cur = f32::cast_from(extract_lane::<OutElem, OutW>(vec, lane));
            let updated = insert_lane::<OutElem, OutW>(
                vec,
                lane,
                OutElem::cast_from(monoid_combine_f32(monoid, cur, val)),
            );
            out_view.write(line, updated);
        }
        i += CUBE_DIM as usize;
    }
}
