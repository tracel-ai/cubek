//! Single-task contraction microkernels (`UnitRegisters`, `PlaneShuffle`, `PlaneFragment`)
//! parameterized by [`Semiring`].

use cubecl::tile::{Dimension, Region, Semiring, SoftwareMatmul, Space, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

use crate::map::base::{extract_lane, row_major_strides};
use crate::scan::{monoid_combine_f32, monoid_identity_f32};

/// Combine two factors under `semiring`'s multiply operator in `f32`.
#[cube]
fn semiring_mul_f32(#[comptime] semiring: Semiring, a: f32, b: f32) -> f32 {
    match comptime!(semiring) {
        Semiring::SumProd => a * b,
        Semiring::MinSum | Semiring::MaxSum => a + b,
    }
}

/// Check whether `out`, `lhs`, and `rhs` form a canonical 2-D matrix tile (`[M, K] x [K, N] -> [M, N]`)
/// whose dimensions match `Tile::accumulator` / `Tile::register_accumulator` directly.
fn is_direct_2d_matrix(lhs: &Space, rhs: &Space, out: &Space, contracted: &[Dimension]) -> bool {
    contracted.len() == 1
        && out.rank() == 2
        && lhs.rank() == 2
        && rhs.rank() == 2
        && lhs.contains(contracted[0])
        && rhs.contains(contracted[0])
        && !out.contains(contracted[0])
}

/// General N-D semiring contraction over arbitrary batch/free/contracted dimensions, strided
/// across `(start, stride)` output cells.
#[allow(
    clippy::needless_range_loop,
    reason = "cube #[unroll] loops require integer range iteration"
)]
#[cube]
fn contract_strided(
    lhs: &Tile,
    rhs: &Tile,
    out: &mut Tile,
    #[comptime] semiring: Semiring,
    #[comptime] contracted: Vec<Dimension>,
    start: usize,
    stride: usize,
) {
    let define!(LhsE) = lhs.element();
    let define!(RhsE) = rhs.element();
    let define!(OutE) = out.element();
    let size!(LhsW) = lhs.vector_size();
    let size!(RhsW) = rhs.vector_size();
    let size!(OutW) = out.vector_size();

    let lhs_space = lhs.space();
    let rhs_space = rhs.space();
    let out_space = out.space();
    let out_strides = comptime!(row_major_strides(&out_space));
    let lhs_strides = comptime!(row_major_strides(&lhs_space));
    let rhs_strides = comptime!(row_major_strides(&rhs_space));
    let out_cells = comptime!(out_space.cells());
    let add_monoid = comptime!(semiring.add());

    let contract_count = comptime!(contracted.len());
    let k_total = comptime!(
        contracted
            .iter()
            .map(|&d| lhs_space.extent(d).max(1))
            .product::<usize>()
    );
    let k_strides = comptime!({
        let mut s = vec![1usize; contracted.len()];
        let mut acc = 1usize;
        for i in (0..contracted.len()).rev() {
            s[i] = acc;
            acc *= lhs_space.extent(contracted[i]).max(1);
        }
        s
    });

    let lhs_view = lhs.flat::<LhsE, LhsW>();
    let rhs_view = rhs.flat::<RhsE, RhsW>();
    let mut out_view = out.flat_mut::<OutE, OutW>();
    let out_w = OutW::value();
    let total_lines = comptime!(out_cells.div_ceil(out_w));

    let mut line = start;
    while line < total_lines {
        let mut out_vec = Vector::<OutE, OutW>::empty();
        #[unroll]
        for lane in 0..OutW::value() {
            let out_idx = line * OutW::value() + lane;
            if out_idx < out_cells {
                let mut lhs_base = 0usize;
                let lhs_rank = comptime!(lhs_space.rank());
                #[unroll]
                for i in 0..lhs_rank {
                    let dim = comptime!(lhs_space.dimension_at(i));
                    let out_pos = comptime!(
                        (0..out_space.rank()).find(|&k| out_space.dimension_at(k) == dim)
                    );
                    if comptime!(out_pos.is_some()) {
                        let k = comptime!(out_pos.unwrap());
                        let coord = (out_idx / comptime!(out_strides[k]))
                            % comptime!(out_space.extent(dim));
                        lhs_base += coord * comptime!(lhs_strides[i]);
                    }
                }

                let mut rhs_base = 0usize;
                let rhs_rank = comptime!(rhs_space.rank());
                #[unroll]
                for i in 0..rhs_rank {
                    let dim = comptime!(rhs_space.dimension_at(i));
                    let out_pos = comptime!(
                        (0..out_space.rank()).find(|&k| out_space.dimension_at(k) == dim)
                    );
                    if comptime!(out_pos.is_some()) {
                        let k = comptime!(out_pos.unwrap());
                        let coord = (out_idx / comptime!(out_strides[k]))
                            % comptime!(out_space.extent(dim));
                        rhs_base += coord * comptime!(rhs_strides[i]);
                    }
                }

                let mut acc = monoid_identity_f32(add_monoid);
                for k_flat in 0..k_total {
                    let mut lhs_off = lhs_base;
                    let mut rhs_off = rhs_base;
                    #[unroll]
                    for c in 0..contract_count {
                        let cdim = comptime!(contracted[c]);
                        let cext = comptime!(lhs_space.extent(cdim).max(1));
                        let k_coord = (k_flat / comptime!(k_strides[c])) % cext;
                        let lhs_pos = comptime!(
                            (0..lhs_space.rank()).find(|&i| lhs_space.dimension_at(i) == cdim)
                        );
                        let rhs_pos = comptime!(
                            (0..rhs_space.rank()).find(|&i| rhs_space.dimension_at(i) == cdim)
                        );
                        if comptime!(lhs_pos.is_some()) {
                            lhs_off += k_coord * comptime!(lhs_strides[lhs_pos.unwrap()]);
                        }
                        if comptime!(rhs_pos.is_some()) {
                            rhs_off += k_coord * comptime!(rhs_strides[rhs_pos.unwrap()]);
                        }
                    }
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

                out_vec.insert(lane, OutE::cast_from(acc));
            }
        }
        out_view.write(line, out_vec);
        line += stride;
    }
}

/// Single-task `UnitRegisters` contraction over `region`.
#[cube]
pub fn contract_unit_registers(
    _region: &Region,
    lhs: &Tile,
    rhs: &Tile,
    out: &mut Tile,
    #[comptime] semiring: Semiring,
    #[comptime] contracted: Vec<Dimension>,
) {
    let lhs_space = lhs.space();
    let rhs_space = rhs.space();
    let out_space = out.space();
    let direct = comptime!(
        is_direct_2d_matrix(&lhs_space, &rhs_space, &out_space, &contracted)
            && out_space.cells() <= 16
    );
    if comptime!(direct) {
        let mut acc = out.register_accumulator::<f32>(
            lhs,
            rhs,
            comptime!(SoftwareMatmul::with_register_budget(64)),
            semiring,
        );
        acc.mm(lhs, rhs);
        let dst = out.clone();
        acc.drained_into(&dst);
    } else {
        contract_strided(lhs, rhs, out, semiring, contracted, 0usize, 1usize);
    }
}

/// Single-task `PlaneShuffle` contraction over `region`.
#[cube]
pub fn contract_plane_shuffle(
    _region: &Region,
    lhs: &Tile,
    rhs: &Tile,
    out: &mut Tile,
    #[comptime] semiring: Semiring,
    #[comptime] contracted: Vec<Dimension>,
) {
    contract_strided(
        lhs,
        rhs,
        out,
        semiring,
        contracted,
        UNIT_POS_PLANE as usize,
        PLANE_DIM as usize,
    );
}

/// Single-task `PlaneFragment` contraction over `region` (uses hardware matrix instructions via
/// `Tile::accumulator` whenever the tile matches a 2-D matrix instruction shape).
#[cube]
pub fn contract_plane_fragment(
    _region: &Region,
    lhs: &Tile,
    rhs: &Tile,
    out: &mut Tile,
    #[comptime] semiring: Semiring,
    #[comptime] contracted: Vec<Dimension>,
) {
    let lhs_space = lhs.space();
    let rhs_space = rhs.space();
    let out_space = out.space();
    let lhs_shared = lhs.is_shared();
    let rhs_shared = rhs.is_shared();
    let direct_mma = comptime!(
        is_direct_2d_matrix(&lhs_space, &rhs_space, &out_space, &contracted)
            && semiring == Semiring::SumProd
            && lhs_shared
            && rhs_shared
    );
    if comptime!(direct_mma) {
        let mut acc = out.accumulator::<f32>(lhs, rhs, semiring);
        acc.mm(lhs, rhs);
        let dst = out.clone();
        acc.drained_into(&dst);
    } else {
        contract_strided(
            lhs,
            rhs,
            out,
            semiring,
            contracted,
            UNIT_POS as usize,
            CUBE_DIM as usize,
        );
    }
}
