//! Hardware-parallel cooperative `Plane` and `Cube` reductions along contiguous trailing
//! dimensions using vectorized loads, warp intrinsics (`plane_sum`, `plane_max`, `plane_min`,
//! `plane_prod`), and minimal shared-memory cross-plane merges.

use cubecl::tile::{Dimension, Monoid, Space, Tile};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_std::expr::ReductionAlgebra;

use crate::indexing::{monoid_combine_f32, monoid_identity_f32};

/// Maximum planes per cube supported by CUDA/Metal/WGPU hardware (`32 * 32 = 1024` units).
const MAX_CUBE_PLANE_COUNT: usize = 32;

/// Whether `dims` is a contiguous trailing suffix of `in_space` in exact order and the remaining
/// prefix matches `out_space` in exact order, enabling direct coalesced cooperative reduction with
/// zero per-item coordinate projection.
pub fn is_contiguous_trailing_reduction(
    in_space: &Space,
    out_space: &Space,
    dims: &[Dimension],
) -> bool {
    let in_rank = in_space.rank();
    let out_rank = out_space.rank();
    let red_rank = dims.len();
    if red_rank == 0 || out_rank + red_rank != in_rank {
        return false;
    }
    for i in 0..out_rank {
        let d = out_space.dimension_at(i);
        if in_space.dimension_at(i) != d || in_space.extent(d) != out_space.extent(d) {
            return false;
        }
    }
    for i in out_rank..in_rank {
        if in_space.dimension_at(i) != dims[i - out_rank] {
            return false;
        }
    }
    true
}

#[cube]
fn fold_scalar_row<InE: Numeric, InW: Size>(
    input: &Tile,
    row_line_base: usize,
    row_lines: usize,
    tid: usize,
    stride: usize,
    #[comptime] monoid: Monoid,
) -> f32 {
    let in_view = input.flat::<InE, InW>();
    let mut acc = monoid_identity_f32(monoid);
    let mut l = tid;
    while l < row_lines {
        let vec = in_view.read(row_line_base + l);
        #[unroll]
        for k in 0..InW::value() {
            let x = f32::cast_from(vec.extract(k));
            acc = monoid_combine_f32(monoid, acc, x);
        }
        l += stride;
    }
    acc
}

#[cube]
fn fold_sum_of_squares_row<InE: Numeric, InW: Size>(
    input: &Tile,
    row_line_base: usize,
    row_lines: usize,
    tid: usize,
    stride: usize,
) -> f32 {
    let in_view = input.flat::<InE, InW>();
    let mut acc = 0.0f32;
    let mut l = tid;
    while l < row_lines {
        let vec = in_view.read(row_line_base + l);
        #[unroll]
        for k in 0..InW::value() {
            let x = f32::cast_from(vec.extract(k));
            acc += x * x;
        }
        l += stride;
    }
    acc
}

#[cube]
fn fold_max_abs_row<InE: Numeric, InW: Size>(
    input: &Tile,
    row_line_base: usize,
    row_lines: usize,
    tid: usize,
    stride: usize,
) -> f32 {
    let in_view = input.flat::<InE, InW>();
    let mut acc = 0.0f32;
    let mut l = tid;
    while l < row_lines {
        let vec = in_view.read(row_line_base + l);
        #[unroll]
        for k in 0..InW::value() {
            let x = f32::cast_from(vec.extract(k)).abs();
            acc = acc.max(x);
        }
        l += stride;
    }
    acc
}

#[cube]
fn plane_reduce_monoid(val: f32, #[comptime] monoid: Monoid) -> f32 {
    match comptime!(monoid) {
        Monoid::Sum => plane_sum(val),
        Monoid::Prod => plane_prod(val),
        Monoid::Max => plane_max(val),
        Monoid::Min => plane_min(val),
    }
}

#[cube]
fn merge_monoid_across_cube(
    plane_val: f32,
    #[comptime] monoid: Monoid,
    smem: &mut Shared<[f32]>,
) -> f32 {
    let num_planes = (CUBE_DIM / PLANE_DIM) as usize;
    let plane_id = (UNIT_POS / PLANE_DIM) as usize;
    if UNIT_POS_PLANE == 0 {
        smem[plane_id] = plane_val;
    }
    sync_cube();
    let mut total = monoid_identity_f32(monoid);
    for p in 0..num_planes {
        total = monoid_combine_f32(monoid, total, smem[p]);
    }
    sync_cube();
    total
}

#[cube]
fn reduce_row_simple_plane<InE: Numeric, InW: Size>(
    input: &Tile,
    row_line_base: usize,
    row_lines: usize,
    #[comptime] algebra: ReductionAlgebra,
) -> f32 {
    let tid = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    match comptime!(algebra) {
        ReductionAlgebra::Scalar(m) => {
            let partial = fold_scalar_row::<InE, InW>(input, row_line_base, row_lines, tid, stride, m);
            plane_reduce_monoid(partial, m)
        }
        ReductionAlgebra::SumOfSquares => {
            let partial =
                fold_sum_of_squares_row::<InE, InW>(input, row_line_base, row_lines, tid, stride);
            plane_sum(partial)
        }
        ReductionAlgebra::MaxAbs => {
            let partial = fold_max_abs_row::<InE, InW>(input, row_line_base, row_lines, tid, stride);
            plane_max(partial)
        }
        ReductionAlgebra::OnlineSoftmax => {
            reduce_online_softmax_plane::<InE, InW>(input, row_line_base, row_lines)
        }
        ReductionAlgebra::ArgMax => {
            reduce_arg_extrema_plane::<InE, InW>(input, row_line_base, row_lines, true)
        }
        ReductionAlgebra::ArgMin => {
            reduce_arg_extrema_plane::<InE, InW>(input, row_line_base, row_lines, false)
        }
        ReductionAlgebra::Welford => {
            reduce_welford_plane::<InE, InW>(input, row_line_base, row_lines)
        }
        ReductionAlgebra::OnlineSoftmaxProduct | ReductionAlgebra::TopK { .. } => {
            comptime!(panic!(
                "OnlineSoftmaxProduct requires auxiliary values and TopK is declined at prepare"
            ));
            #[allow(unreachable_code)]
            f32::new(0.0)
        }
    }
}

#[cube]
fn reduce_online_softmax_plane<InE: Numeric, InW: Size>(
    input: &Tile,
    row_line_base: usize,
    row_lines: usize,
) -> f32 {
    let in_view = input.flat::<InE, InW>();
    let neg_inf = f32::new(f64::NEG_INFINITY);
    let mut m = neg_inf;
    let mut l = 0.0f32;
    let mut line = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    while line < row_lines {
        let vec = in_view.read(row_line_base + line);
        #[unroll]
        for k in 0..InW::value() {
            let x = f32::cast_from(vec.extract(k));
            let m_new = m.max(x);
            let scale = select(m == neg_inf, 0.0f32, (m - m_new).exp());
            let term = select(x == neg_inf, 0.0f32, (x - m_new).exp());
            l = l * scale + term;
            m = m_new;
        }
        line += stride;
    }
    let m_all = plane_max(m);
    let l_adj = select(m == neg_inf, 0.0f32, l * (m - m_all).exp());
    let l_all = plane_sum(l_adj);
    m_all + l_all.ln()
}

#[cube]
fn reduce_arg_extrema_plane<InE: Numeric, InW: Size>(
    input: &Tile,
    row_line_base: usize,
    row_lines: usize,
    #[comptime] find_max: bool,
) -> f32 {
    let in_view = input.flat::<InE, InW>();
    let init_val = if comptime!(find_max) {
        f32::new(f64::NEG_INFINITY)
    } else {
        f32::new(f64::INFINITY)
    };
    let mut best_val = init_val;
    let mut best_idx = u32::new(u32::MAX as i64);
    let mut line = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    while line < row_lines {
        let vec = in_view.read(row_line_base + line);
        #[unroll]
        for k in 0..InW::value() {
            let x = f32::cast_from(vec.extract(k));
            let idx = (line * InW::value() + k) as u32;
            let better = if comptime!(find_max) {
                x > best_val || (best_idx == u32::MAX && x == best_val)
            } else {
                x < best_val || (best_idx == u32::MAX && x == best_val)
            };
            best_val = select(better, x, best_val);
            best_idx = select(better, idx, best_idx);
        }
        line += stride;
    }
    let win_val = if comptime!(find_max) {
        plane_max(best_val)
    } else {
        plane_min(best_val)
    };
    let cand_idx = select(best_val == win_val, best_idx, u32::MAX);
    let win_idx = plane_min(cand_idx);
    f32::cast_from(select(win_idx == u32::MAX, 0u32, win_idx))
}

#[cube]
fn reduce_welford_plane<InE: Numeric, InW: Size>(
    input: &Tile,
    row_line_base: usize,
    row_lines: usize,
) -> f32 {
    let in_view = input.flat::<InE, InW>();
    let mut count = 0.0f32;
    let mut mean = 0.0f32;
    let mut m2 = 0.0f32;
    let mut line = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    while line < row_lines {
        let vec = in_view.read(row_line_base + line);
        #[unroll]
        for k in 0..InW::value() {
            let x = f32::cast_from(vec.extract(k));
            count += 1.0f32;
            let delta = x - mean;
            mean += delta / count;
            let delta2 = x - mean;
            m2 += delta * delta2;
        }
        line += stride;
    }
    let total_count = plane_sum(count);
    let total_sum = plane_sum(count * mean);
    let global_mean = select(total_count > 0.0f32, total_sum / total_count, 0.0f32);
    let delta = mean - global_mean;
    let total_m2 = plane_sum(m2 + count * delta * delta);
    select(total_count > 0.0f32, total_m2 / total_count, 0.0f32)
}

#[cube]
fn reduce_row_cube_wide<InE: Numeric, InW: Size>(
    input: &Tile,
    row_line_base: usize,
    row_lines: usize,
    #[comptime] algebra: ReductionAlgebra,
    smem_a: &mut Shared<[f32]>,
    smem_b: &mut Shared<[f32]>,
    smem_c: &mut Shared<[f32]>,
    smem_idx: &mut Shared<[u32]>,
) -> f32 {
    let tid = UNIT_POS as usize;
    let stride = CUBE_DIM as usize;
    match comptime!(algebra) {
        ReductionAlgebra::Scalar(m) => {
            let partial = fold_scalar_row::<InE, InW>(input, row_line_base, row_lines, tid, stride, m);
            let plane_val = plane_reduce_monoid(partial, m);
            merge_monoid_across_cube(plane_val, m, smem_a)
        }
        ReductionAlgebra::SumOfSquares => {
            let partial =
                fold_sum_of_squares_row::<InE, InW>(input, row_line_base, row_lines, tid, stride);
            let plane_val = plane_sum(partial);
            merge_monoid_across_cube(plane_val, Monoid::Sum, smem_a)
        }
        ReductionAlgebra::MaxAbs => {
            let partial = fold_max_abs_row::<InE, InW>(input, row_line_base, row_lines, tid, stride);
            let plane_val = plane_max(partial);
            merge_monoid_across_cube(plane_val, Monoid::Max, smem_a)
        }
        ReductionAlgebra::OnlineSoftmax => {
            reduce_online_softmax_cube::<InE, InW>(input, row_line_base, row_lines, smem_a, smem_b)
        }
        ReductionAlgebra::ArgMax => reduce_arg_extrema_cube::<InE, InW>(
            input,
            row_line_base,
            row_lines,
            true,
            smem_a,
            smem_idx,
        ),
        ReductionAlgebra::ArgMin => reduce_arg_extrema_cube::<InE, InW>(
            input,
            row_line_base,
            row_lines,
            false,
            smem_a,
            smem_idx,
        ),
        ReductionAlgebra::Welford => reduce_welford_cube::<InE, InW>(
            input,
            row_line_base,
            row_lines,
            smem_a,
            smem_b,
            smem_c,
        ),
        ReductionAlgebra::OnlineSoftmaxProduct | ReductionAlgebra::TopK { .. } => {
            comptime!(panic!(
                "OnlineSoftmaxProduct requires auxiliary values and TopK is declined at prepare"
            ));
            #[allow(unreachable_code)]
            f32::new(0.0)
        }
    }
}

#[cube]
fn reduce_online_softmax_cube<InE: Numeric, InW: Size>(
    input: &Tile,
    row_line_base: usize,
    row_lines: usize,
    smem_m: &mut Shared<[f32]>,
    smem_l: &mut Shared<[f32]>,
) -> f32 {
    let in_view = input.flat::<InE, InW>();
    let neg_inf = f32::new(f64::NEG_INFINITY);
    let mut m = neg_inf;
    let mut l = 0.0f32;
    let mut line = UNIT_POS as usize;
    let stride = CUBE_DIM as usize;
    while line < row_lines {
        let vec = in_view.read(row_line_base + line);
        #[unroll]
        for k in 0..InW::value() {
            let x = f32::cast_from(vec.extract(k));
            let m_new = m.max(x);
            let scale = select(m == neg_inf, 0.0f32, (m - m_new).exp());
            let term = select(x == neg_inf, 0.0f32, (x - m_new).exp());
            l = l * scale + term;
            m = m_new;
        }
        line += stride;
    }
    let m_p = plane_max(m);
    let l_p = plane_sum(select(m == neg_inf, 0.0f32, l * (m - m_p).exp()));
    let num_planes = (CUBE_DIM / PLANE_DIM) as usize;
    let plane_id = (UNIT_POS / PLANE_DIM) as usize;
    if UNIT_POS_PLANE == 0 {
        smem_m[plane_id] = m_p;
        smem_l[plane_id] = l_p;
    }
    sync_cube();
    let mut m_all = neg_inf;
    let mut l_all = 0.0f32;
    for p in 0..num_planes {
        let mp = smem_m[p];
        let lp = smem_l[p];
        let m_new = m_all.max(mp);
        let s_old = select(m_all == neg_inf, 0.0f32, (m_all - m_new).exp());
        let s_new = select(mp == neg_inf, 0.0f32, (mp - m_new).exp());
        l_all = l_all * s_old + lp * s_new;
        m_all = m_new;
    }
    sync_cube();
    m_all + l_all.ln()
}

#[cube]
fn reduce_arg_extrema_cube<InE: Numeric, InW: Size>(
    input: &Tile,
    row_line_base: usize,
    row_lines: usize,
    #[comptime] find_max: bool,
    smem_v: &mut Shared<[f32]>,
    smem_idx: &mut Shared<[u32]>,
) -> f32 {
    let in_view = input.flat::<InE, InW>();
    let init_val = if comptime!(find_max) {
        f32::new(f64::NEG_INFINITY)
    } else {
        f32::new(f64::INFINITY)
    };
    let mut best_val = init_val;
    let mut best_idx = u32::new(u32::MAX as i64);
    let mut line = UNIT_POS as usize;
    let stride = CUBE_DIM as usize;
    while line < row_lines {
        let vec = in_view.read(row_line_base + line);
        #[unroll]
        for k in 0..InW::value() {
            let x = f32::cast_from(vec.extract(k));
            let idx = (line * InW::value() + k) as u32;
            let better = if comptime!(find_max) {
                x > best_val || (best_idx == u32::MAX && x == best_val)
            } else {
                x < best_val || (best_idx == u32::MAX && x == best_val)
            };
            best_val = select(better, x, best_val);
            best_idx = select(better, idx, best_idx);
        }
        line += stride;
    }
    let win_val = if comptime!(find_max) {
        plane_max(best_val)
    } else {
        plane_min(best_val)
    };
    let cand_idx = select(best_val == win_val, best_idx, u32::MAX);
    let win_idx = plane_min(cand_idx);
    let num_planes = (CUBE_DIM / PLANE_DIM) as usize;
    let plane_id = (UNIT_POS / PLANE_DIM) as usize;
    if UNIT_POS_PLANE == 0 {
        smem_v[plane_id] = win_val;
        smem_idx[plane_id] = win_idx;
    }
    sync_cube();
    let mut g_val = init_val;
    let mut g_idx = u32::new(u32::MAX as i64);
    for p in 0..num_planes {
        let pv = smem_v[p];
        let pi = smem_idx[p];
        let better = if comptime!(find_max) {
            pv > g_val || (pv == g_val && pi < g_idx)
        } else {
            pv < g_val || (pv == g_val && pi < g_idx)
        };
        g_val = select(better, pv, g_val);
        g_idx = select(better, pi, g_idx);
    }
    sync_cube();
    f32::cast_from(select(g_idx == u32::MAX, 0u32, g_idx))
}

#[cube]
fn reduce_welford_cube<InE: Numeric, InW: Size>(
    input: &Tile,
    row_line_base: usize,
    row_lines: usize,
    smem_c: &mut Shared<[f32]>,
    smem_mean: &mut Shared<[f32]>,
    smem_m2: &mut Shared<[f32]>,
) -> f32 {
    let in_view = input.flat::<InE, InW>();
    let mut count = 0.0f32;
    let mut mean = 0.0f32;
    let mut m2 = 0.0f32;
    let mut line = UNIT_POS as usize;
    let stride = CUBE_DIM as usize;
    while line < row_lines {
        let vec = in_view.read(row_line_base + line);
        #[unroll]
        for k in 0..InW::value() {
            let x = f32::cast_from(vec.extract(k));
            count += 1.0f32;
            let delta = x - mean;
            mean += delta / count;
            let delta2 = x - mean;
            m2 += delta * delta2;
        }
        line += stride;
    }
    let p_count = plane_sum(count);
    let p_mean = select(p_count > 0.0f32, plane_sum(count * mean) / p_count, 0.0f32);
    let p_delta = mean - p_mean;
    let p_m2 = plane_sum(m2 + count * p_delta * p_delta);

    let num_planes = (CUBE_DIM / PLANE_DIM) as usize;
    let plane_id = (UNIT_POS / PLANE_DIM) as usize;
    if UNIT_POS_PLANE == 0 {
        smem_c[plane_id] = p_count;
        smem_mean[plane_id] = p_mean;
        smem_m2[plane_id] = p_m2;
    }
    sync_cube();
    let mut total_count = 0.0f32;
    let mut total_sum = 0.0f32;
    for p in 0..num_planes {
        total_count += smem_c[p];
        total_sum += smem_c[p] * smem_mean[p];
    }
    let g_mean = select(total_count > 0.0f32, total_sum / total_count, 0.0f32);
    let mut total_m2 = 0.0f32;
    for p in 0..num_planes {
        let d = smem_mean[p] - g_mean;
        total_m2 += smem_m2[p] + smem_c[p] * d * d;
    }
    sync_cube();
    select(total_count > 0.0f32, total_m2 / total_count, 0.0f32)
}

/// Cooperative plane-per-output-line reduction along contiguous trailing reduced dimensions.
///
/// Each plane owns disjoint output vector lines (`PLANE_POS`, striding by `CUBE_DIM / PLANE_DIM`),
/// so zero cross-plane barriers are issued.
#[cube]
pub fn reduce_trailing_plane_per_row(
    input: &Tile,
    out: &mut Tile,
    #[comptime] algebra: ReductionAlgebra,
    #[comptime] r_total: usize,
    #[comptime] multi_plane: bool,
) {
    let define!(InE) = input.element();
    let size!(InW) = input.vector_size();
    let define!(OutE) = out.element();
    let size!(OutW) = out.vector_size();
    let out_cells = comptime!(out.space().cells().max(1));
    let out_w = OutW::value();
    let in_w = InW::value();
    let row_lines = comptime!(r_total / in_w);
    let total_out_lines = comptime!(out_cells.div_ceil(out_w));
    let mut out_view = out.flat_mut::<OutE, OutW>();

    let plane_start = if comptime!(multi_plane) {
        (UNIT_POS / PLANE_DIM) as usize
    } else {
        usize::new(0)
    };
    let plane_stride = if comptime!(multi_plane) {
        (CUBE_DIM / PLANE_DIM) as usize
    } else {
        usize::new(1)
    };

    let mut out_line = plane_start;
    while out_line < total_out_lines {
        let mut out_vec = Vector::<OutE, OutW>::empty();
        #[unroll]
        for lane in 0..OutW::value() {
            let out_idx = out_line * OutW::value() + lane;
            if out_idx < out_cells {
                let val = reduce_row_simple_plane::<InE, InW>(
                    input,
                    out_idx * row_lines,
                    row_lines,
                    algebra,
                );
                out_vec.insert(lane, OutE::cast_from(val));
            }
        }
        if UNIT_POS_PLANE == 0 {
            out_view.write(out_line, out_vec);
        }
        out_line += plane_stride;
    }
}

/// Cooperative whole-cube reduction along contiguous trailing reduced dimensions.
///
/// Every plane in the cube cooperates on each output row via warp intrinsics plus a tiny
/// cross-plane shared-memory merge (ideal for few-row / single-row decode workloads like
/// `[1, 4096]` RMSNorm).
#[cube]
pub fn reduce_trailing_cube_wide(
    input: &Tile,
    out: &mut Tile,
    #[comptime] algebra: ReductionAlgebra,
    #[comptime] r_total: usize,
) {
    let define!(InE) = input.element();
    let size!(InW) = input.vector_size();
    let define!(OutE) = out.element();
    let size!(OutW) = out.vector_size();
    let out_cells = comptime!(out.space().cells().max(1));
    let out_w = OutW::value();
    let in_w = InW::value();
    let row_lines = comptime!(r_total / in_w);
    let total_out_lines = comptime!(out_cells.div_ceil(out_w));
    let mut out_view = out.flat_mut::<OutE, OutW>();

    let mut smem_a = Shared::<[f32]>::new_slice(MAX_CUBE_PLANE_COUNT);
    let mut smem_b = Shared::<[f32]>::new_slice(MAX_CUBE_PLANE_COUNT);
    let mut smem_c = Shared::<[f32]>::new_slice(MAX_CUBE_PLANE_COUNT);
    let mut smem_idx = Shared::<[u32]>::new_slice(MAX_CUBE_PLANE_COUNT);

    for out_line in 0..total_out_lines {
        let mut out_vec = Vector::<OutE, OutW>::empty();
        #[unroll]
        for lane in 0..OutW::value() {
            let out_idx = out_line * OutW::value() + lane;
            if out_idx < out_cells {
                let val = reduce_row_cube_wide::<InE, InW>(
                    input,
                    out_idx * row_lines,
                    row_lines,
                    algebra,
                    &mut smem_a,
                    &mut smem_b,
                    &mut smem_c,
                    &mut smem_idx,
                );
                out_vec.insert(lane, OutE::cast_from(val));
            }
        }
        if UNIT_POS == 0 {
            out_view.write(out_line, out_vec);
        }
    }
}
