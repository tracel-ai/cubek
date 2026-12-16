//! General N-D semiring contraction strided across output vector lines.

use cubecl::tile::{Dimension, Semiring, Space, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

use crate::indexing::{
    advance_along_dims, extract_lane, monoid_combine_f32, monoid_identity_f32, project_base_offset,
    semiring_mul_f32, subspace_strides,
};

/// Compute one output cell `out_idx` of `lhs * rhs` contracted over `contracted` under `semiring`.
#[cube]
fn contract_cell(
    lhs: &Tile,
    rhs: &Tile,
    out_idx: usize,
    #[comptime] out_space: Space,
    #[comptime] semiring: Semiring,
    #[comptime] contracted: Vec<Dimension>,
) -> f32 {
    let define!(LhsE) = lhs.element();
    let define!(RhsE) = rhs.element();
    let size!(LhsW) = lhs.vector_size();
    let size!(RhsW) = rhs.vector_size();

    let lhs_space = lhs.space();
    let rhs_space = rhs.space();
    let (_, k_total) = comptime!(subspace_strides(&lhs_space, &contracted));
    let add_monoid = comptime!(semiring.add());

    let lhs_base = project_base_offset(
        out_idx,
        comptime!(out_space.clone()),
        comptime!(lhs_space.clone()),
    );
    let rhs_base = project_base_offset(out_idx, out_space, comptime!(rhs_space.clone()));

    let lhs_view = lhs.flat::<LhsE, LhsW>();
    let rhs_view = rhs.flat::<RhsE, RhsW>();

    let mut acc = monoid_identity_f32(add_monoid);
    for k_flat in 0..k_total {
        let lhs_off = advance_along_dims(
            lhs_base,
            k_flat,
            comptime!(lhs_space.clone()),
            comptime!(lhs_space.clone()),
            comptime!(contracted.clone()),
        );
        let rhs_off = advance_along_dims(
            rhs_base,
            k_flat,
            comptime!(lhs_space.clone()),
            comptime!(rhs_space.clone()),
            comptime!(contracted.clone()),
        );
        let a = f32::cast_from(extract_lane::<LhsE, LhsW>(
            lhs_view.read(lhs_off / LhsW::value()),
            lhs_off % LhsW::value(),
        ));
        let b = f32::cast_from(extract_lane::<RhsE, RhsW>(
            rhs_view.read(rhs_off / RhsW::value()),
            rhs_off % RhsW::value(),
        ));
        acc = monoid_combine_f32(add_monoid, acc, semiring_mul_f32(semiring, a, b));
    }
    acc
}

/// Evaluate one lane of `out_vec` if `out_idx < out_cells`.
#[cube]
fn write_contract_lane<OutE: Numeric, OutW: Size>(
    lhs: &Tile,
    rhs: &Tile,
    out_vec: &mut Vector<OutE, OutW>,
    #[comptime] lane: usize,
    out_idx: usize,
    #[comptime] out_space: Space,
    #[comptime] out_cells: usize,
    #[comptime] semiring: Semiring,
    #[comptime] contracted: Vec<Dimension>,
) {
    if out_idx < out_cells {
        let acc = contract_cell(lhs, rhs, out_idx, out_space, semiring, contracted);
        out_vec.insert(lane, OutE::cast_from(acc));
    }
}

/// General N-D semiring contraction over arbitrary batch, free, and contracted dimensions,
/// distributing output lines across `(start, stride)`.
#[cube]
pub fn contract_strided(
    lhs: &Tile,
    rhs: &Tile,
    out: &mut Tile,
    #[comptime] semiring: Semiring,
    #[comptime] contracted: Vec<Dimension>,
    start: usize,
    stride: usize,
) {
    let define!(OutE) = out.element();
    let size!(OutW) = out.vector_size();
    let out_space = out.space();
    let out_cells = comptime!(out_space.cells());
    let out_w = OutW::value();
    let total_lines = comptime!(out_cells.div_ceil(out_w));
    let mut out_view = out.flat_mut::<OutE, OutW>();

    let mut line = start;
    while line < total_lines {
        let mut out_vec = Vector::<OutE, OutW>::empty();
        #[unroll]
        for lane in 0..OutW::value() {
            let out_idx = line * OutW::value() + lane;
            write_contract_lane::<OutE, OutW>(
                lhs,
                rhs,
                &mut out_vec,
                lane,
                out_idx,
                comptime!(out_space.clone()),
                out_cells,
                semiring,
                comptime!(contracted.clone()),
            );
        }
        out_view.write(line, out_vec);
        line += stride;
    }
}
