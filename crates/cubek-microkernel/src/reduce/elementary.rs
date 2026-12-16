//! Single-task elementary reduction microkernels (`Unit`, `Plane`, `Cube`) parameterized by
//! [`ReductionAlgebra`].

use cubecl::tile::{Dimension, Monoid, Space, Tile};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_std::expr::ReductionAlgebra;

use crate::indexing::{
    UNIT_START, UNIT_STRIDE, advance_along_dims, extract_lane, monoid_combine_f32,
    monoid_identity_f32, project_base_offset, subspace_strides,
};
use crate::reduce::cooperative::{
    is_contiguous_trailing_reduction, reduce_trailing_cube_wide, reduce_trailing_plane_per_row,
};

#[cube]
fn read_reduced_f32(
    input: &Tile,
    in_base: usize,
    r_flat: usize,
    #[comptime] ref_space: Space,
    #[comptime] in_space: Space,
    #[comptime] dims: Vec<Dimension>,
) -> f32 {
    let define!(InE) = input.element();
    let size!(InW) = input.vector_size();
    let in_off = advance_along_dims(in_base, r_flat, ref_space, in_space, dims);
    let in_view = input.flat::<InE, InW>();
    f32::cast_from(extract_lane::<InE, InW>(
        in_view.read(in_off / InW::value()),
        in_off % InW::value(),
    ))
}

#[cube]
fn reduce_scalar(
    input: &Tile,
    in_base: usize,
    #[comptime] in_space: Space,
    #[comptime] dims: Vec<Dimension>,
    #[comptime] r_total: usize,
    #[comptime] monoid: Monoid,
) -> f32 {
    let mut acc = monoid_identity_f32(monoid);
    for r_flat in 0..r_total {
        let x = read_reduced_f32(
            input,
            in_base,
            r_flat,
            comptime!(in_space.clone()),
            comptime!(in_space.clone()),
            comptime!(dims.clone()),
        );
        acc = monoid_combine_f32(monoid, acc, x);
    }
    acc
}

#[cube]
fn reduce_max_abs(
    input: &Tile,
    in_base: usize,
    #[comptime] in_space: Space,
    #[comptime] dims: Vec<Dimension>,
    #[comptime] r_total: usize,
) -> f32 {
    let mut acc = 0.0f32;
    for r_flat in 0..r_total {
        let x = read_reduced_f32(
            input,
            in_base,
            r_flat,
            comptime!(in_space.clone()),
            comptime!(in_space.clone()),
            comptime!(dims.clone()),
        );
        acc = monoid_combine_f32(Monoid::Max, acc, x.abs());
    }
    acc
}

#[cube]
fn reduce_sum_of_squares(
    input: &Tile,
    in_base: usize,
    #[comptime] in_space: Space,
    #[comptime] dims: Vec<Dimension>,
    #[comptime] r_total: usize,
) -> f32 {
    let mut acc = monoid_identity_f32(Monoid::Sum);
    for r_flat in 0..r_total {
        let x = read_reduced_f32(
            input,
            in_base,
            r_flat,
            comptime!(in_space.clone()),
            comptime!(in_space.clone()),
            comptime!(dims.clone()),
        );
        acc = monoid_combine_f32(Monoid::Sum, acc, x * x);
    }
    acc
}

#[cube]
fn reduce_arg_extrema(
    input: &Tile,
    in_base: usize,
    #[comptime] in_space: Space,
    #[comptime] dims: Vec<Dimension>,
    #[comptime] r_total: usize,
    #[comptime] find_max: bool,
) -> f32 {
    let init = if comptime!(find_max) {
        f32::new(f64::NEG_INFINITY)
    } else {
        f32::new(f64::INFINITY)
    };
    let mut best_val = init;
    let mut best_idx = 0u32;
    for r_flat in 0..r_total {
        let x = read_reduced_f32(
            input,
            in_base,
            r_flat,
            comptime!(in_space.clone()),
            comptime!(in_space.clone()),
            comptime!(dims.clone()),
        );
        let better = is_better_extremum(x, best_val, find_max);
        best_val = select(better, x, best_val);
        best_idx = select(better, r_flat as u32, best_idx);
    }
    f32::cast_from(best_idx)
}

#[cube]
fn is_better_extremum(x: f32, best: f32, #[comptime] find_max: bool) -> bool {
    if comptime!(find_max) {
        x > best
    } else {
        x < best
    }
}

#[cube]
fn reduce_online_softmax(
    input: &Tile,
    in_base: usize,
    #[comptime] in_space: Space,
    #[comptime] dims: Vec<Dimension>,
    #[comptime] r_total: usize,
) -> f32 {
    let neg_inf = f32::new(f64::NEG_INFINITY);
    let mut m = neg_inf;
    let mut l = 0.0f32;
    for r_flat in 0..r_total {
        let x = read_reduced_f32(
            input,
            in_base,
            r_flat,
            comptime!(in_space.clone()),
            comptime!(in_space.clone()),
            comptime!(dims.clone()),
        );
        let m_new = monoid_combine_f32(Monoid::Max, m, x);
        let scale = select(m == neg_inf, 0.0f32, (m - m_new).exp());
        let term = select(x == neg_inf, 0.0f32, (x - m_new).exp());
        l = l * scale + term;
        m = m_new;
    }
    m + l.ln()
}

#[cube]
fn reduce_welford(
    input: &Tile,
    in_base: usize,
    #[comptime] in_space: Space,
    #[comptime] dims: Vec<Dimension>,
    #[comptime] r_total: usize,
) -> f32 {
    let mut count = 0.0f32;
    let mut mean = 0.0f32;
    let mut m2 = 0.0f32;
    for r_flat in 0..r_total {
        let x = read_reduced_f32(
            input,
            in_base,
            r_flat,
            comptime!(in_space.clone()),
            comptime!(in_space.clone()),
            comptime!(dims.clone()),
        );
        count += 1.0f32;
        let delta = x - mean;
        mean += delta / count;
        let delta2 = x - mean;
        m2 += delta * delta2;
    }
    select(count > 0.0f32, m2 / count, 0.0f32)
}

#[cube]
fn reduce_cell(
    input: &Tile,
    out_idx: usize,
    #[comptime] out_space: Space,
    #[comptime] algebra: ReductionAlgebra,
    #[comptime] dims: Vec<Dimension>,
) -> f32 {
    let in_space = input.space();
    let (_, r_total) = comptime!(subspace_strides(&in_space, &dims));
    let in_base = project_base_offset(out_idx, out_space, comptime!(in_space.clone()));
    match comptime!(algebra) {
        ReductionAlgebra::Scalar(monoid) => {
            reduce_scalar(input, in_base, in_space, dims, r_total, monoid)
        }
        ReductionAlgebra::MaxAbs => reduce_max_abs(input, in_base, in_space, dims, r_total),
        ReductionAlgebra::SumOfSquares => {
            reduce_sum_of_squares(input, in_base, in_space, dims, r_total)
        }
        ReductionAlgebra::ArgMax => {
            reduce_arg_extrema(input, in_base, in_space, dims, r_total, true)
        }
        ReductionAlgebra::ArgMin => {
            reduce_arg_extrema(input, in_base, in_space, dims, r_total, false)
        }
        ReductionAlgebra::OnlineSoftmax => {
            reduce_online_softmax(input, in_base, in_space, dims, r_total)
        }
        ReductionAlgebra::Welford => reduce_welford(input, in_base, in_space, dims, r_total),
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
fn write_reduce_lane<OutE: Numeric, OutW: Size>(
    input: &Tile,
    out_vec: &mut Vector<OutE, OutW>,
    #[comptime] lane: usize,
    out_idx: usize,
    #[comptime] out_space: Space,
    #[comptime] out_cells: usize,
    #[comptime] algebra: ReductionAlgebra,
    #[comptime] dims: Vec<Dimension>,
) {
    if out_idx < out_cells {
        let result = reduce_cell(input, out_idx, out_space, algebra, dims);
        out_vec.insert(lane, OutE::cast_from(result));
    }
}

#[cube]
fn reduce_strided(
    input: &Tile,
    out: &mut Tile,
    #[comptime] algebra: ReductionAlgebra,
    #[comptime] dims: Vec<Dimension>,
    start: usize,
    stride: usize,
) {
    let define!(OutE) = out.element();
    let size!(OutW) = out.vector_size();
    let out_space = out.space();
    let out_cells = comptime!(out_space.cells().max(1));
    let out_w = OutW::value();
    let total_lines = comptime!(out_cells.div_ceil(out_w));
    let mut out_view = out.flat_mut::<OutE, OutW>();

    let mut line = start;
    while line < total_lines {
        let mut out_vec = Vector::<OutE, OutW>::empty();
        #[unroll]
        for lane in 0..OutW::value() {
            let out_idx = line * OutW::value() + lane;
            write_reduce_lane::<OutE, OutW>(
                input,
                &mut out_vec,
                lane,
                out_idx,
                comptime!(out_space.clone()),
                out_cells,
                algebra,
                comptime!(dims.clone()),
            );
        }
        out_view.write(line, out_vec);
        line += stride;
    }
}

/// Unit-scope single-task reduction microkernel.
///
/// # Assumptions
///
/// - Every dimension in `dims` belongs to `input.space()` and is absent from `out.space()`.
/// - `algebra` is one of `Scalar(_)`, `MaxAbs`, `SumOfSquares`, `ArgMax`, `ArgMin`, `Welford`, or
///   `OnlineSoftmax`.
///
/// # Guarantees
///
/// Reduces `input` along `dims` under `algebra` in `f32`, writing every cell of `out`.
#[cube]
pub fn unit_reduce_microkernel(
    input: &Tile,
    out: &mut Tile,
    #[comptime] algebra: ReductionAlgebra,
    #[comptime] dims: Vec<Dimension>,
) {
    reduce_strided(input, out, algebra, dims, UNIT_START, UNIT_STRIDE);
}

/// Plane-scope single-task reduction microkernel.
///
/// Uses warp-cooperative vectorized reductions (`plane_sum`/`plane_max`/`plane_min`/`plane_prod`)
/// along contiguous trailing reduced dimensions, falling back to strided distribution otherwise.
///
/// # Assumptions
///
/// - Every dimension in `dims` belongs to `input.space()` and is absent from `out.space()`.
/// - `algebra` is one of `Scalar(_)`, `MaxAbs`, `SumOfSquares`, `ArgMax`, `ArgMin`, `Welford`, or
///   `OnlineSoftmax`.
/// - Only one plane writes to `out`.
///
/// # Guarantees
///
/// Reduces `input` along `dims` under `algebra` in `f32`, writing every cell of `out`.
#[cube]
pub fn plane_reduce_microkernel(
    input: &Tile,
    out: &mut Tile,
    #[comptime] algebra: ReductionAlgebra,
    #[comptime] dims: Vec<Dimension>,
) {
    let in_space = input.space();
    let out_space = out.space();
    let size!(InW) = input.vector_size();
    let in_w = InW::value();
    let (_, r_total) = comptime!(subspace_strides(&in_space, &dims));
    let can_coop = comptime!(
        is_contiguous_trailing_reduction(&in_space, &out_space, &dims)
            && r_total.is_multiple_of(in_w)
    );
    if comptime!(can_coop) {
        reduce_trailing_plane_per_row(input, out, algebra, r_total, false);
    } else {
        reduce_strided(
            input,
            out,
            algebra,
            dims,
            UNIT_POS_PLANE as usize,
            PLANE_DIM as usize,
        );
    }
}

/// Cube-scope single-task reduction microkernel.
///
/// Uses hardware-parallel warp- and cube-cooperative vectorized reductions along contiguous
/// trailing reduced dimensions (whole-cube merge for few-row decode shapes, zero-barrier
/// plane-per-row for multi-row prefill shapes), falling back to strided distribution otherwise.
///
/// # Assumptions
///
/// - Every dimension in `dims` belongs to `input.space()` and is absent from `out.space()`.
/// - `algebra` is one of `Scalar(_)`, `MaxAbs`, `SumOfSquares`, `ArgMax`, `ArgMin`, `Welford`, or
///   `OnlineSoftmax`.
///
/// # Guarantees
///
/// Reduces `input` along `dims` under `algebra` in `f32`, writing every cell of `out`.
#[cube]
pub fn cube_reduce_microkernel(
    input: &Tile,
    out: &mut Tile,
    #[comptime] algebra: ReductionAlgebra,
    #[comptime] dims: Vec<Dimension>,
) {
    let in_space = input.space();
    let out_space = out.space();
    let size!(InW) = input.vector_size();
    let size!(OutW) = out.vector_size();
    let in_w = InW::value();
    let out_w = OutW::value();
    let (_, r_total) = comptime!(subspace_strides(&in_space, &dims));
    let out_cells = comptime!(out_space.cells().max(1));
    let total_out_lines = comptime!(out_cells.div_ceil(out_w));
    let can_coop = comptime!(
        is_contiguous_trailing_reduction(&in_space, &out_space, &dims)
            && r_total.is_multiple_of(in_w)
    );
    if comptime!(can_coop) {
        if comptime!(total_out_lines < 4) {
            reduce_trailing_cube_wide(input, out, algebra, r_total);
        } else {
            reduce_trailing_plane_per_row(input, out, algebra, r_total, true);
        }
    } else {
        reduce_strided(
            input,
            out,
            algebra,
            dims,
            UNIT_POS as usize,
            CUBE_DIM as usize,
        );
    }
}

#[cube]
fn online_softmax_product_cell(
    scores: &Tile,
    values: &Tile,
    out_idx: usize,
    #[comptime] out_space: Space,
    #[comptime] dims: Vec<Dimension>,
) -> f32 {
    let s_space = scores.space();
    let v_space = values.space();
    let (_, r_total) = comptime!(subspace_strides(&s_space, &dims));
    let s_base = project_base_offset(
        out_idx,
        comptime!(out_space.clone()),
        comptime!(s_space.clone()),
    );
    let v_base = project_base_offset(out_idx, out_space, comptime!(v_space.clone()));
    let neg_inf = f32::new(f64::NEG_INFINITY);

    let mut m = neg_inf;
    let mut l = 0.0f32;
    let mut acc = 0.0f32;
    for r_flat in 0..r_total {
        let s_val = read_reduced_f32(
            scores,
            s_base,
            r_flat,
            comptime!(s_space.clone()),
            comptime!(s_space.clone()),
            comptime!(dims.clone()),
        );
        let v_val = read_reduced_f32(
            values,
            v_base,
            r_flat,
            comptime!(s_space.clone()),
            comptime!(v_space.clone()),
            comptime!(dims.clone()),
        );
        let m_new = monoid_combine_f32(Monoid::Max, m, s_val);
        let alpha = select(l > 0.0f32, (m - m_new).exp(), 0.0f32);
        let p = select(s_val > neg_inf, (s_val - m_new).exp(), 0.0f32);
        l = l * alpha + p;
        acc = acc * alpha + p * v_val;
        m = m_new;
    }
    select(l > 0.0f32, acc / l, 0.0f32)
}

#[cube]
fn write_softmax_product_lane<OE: Numeric, OW: Size>(
    scores: &Tile,
    values: &Tile,
    out_vec: &mut Vector<OE, OW>,
    #[comptime] lane: usize,
    out_idx: usize,
    #[comptime] out_space: Space,
    #[comptime] o_cells: usize,
    #[comptime] dims: Vec<Dimension>,
) {
    if out_idx < o_cells {
        let out_val = online_softmax_product_cell(scores, values, out_idx, out_space, dims);
        out_vec.insert(lane, OE::cast_from(out_val));
    }
}

#[cube]
fn online_softmax_product_strided(
    scores: &Tile,
    values: &Tile,
    out: &mut Tile,
    #[comptime] dims: Vec<Dimension>,
    start: usize,
    stride: usize,
) {
    let define!(OE) = out.element();
    let size!(OW) = out.vector_size();
    let o_space = out.space();
    let o_cells = comptime!(o_space.cells().max(1));
    let out_w = OW::value();
    let total_lines = comptime!(o_cells.div_ceil(out_w));
    let mut o_view = out.flat_mut::<OE, OW>();

    let mut line = start;
    while line < total_lines {
        let mut out_vec = Vector::<OE, OW>::empty();
        #[unroll]
        for lane in 0..OW::value() {
            let out_idx = line * OW::value() + lane;
            write_softmax_product_lane::<OE, OW>(
                scores,
                values,
                &mut out_vec,
                lane,
                out_idx,
                comptime!(o_space.clone()),
                o_cells,
                comptime!(dims.clone()),
            );
        }
        o_view.write(line, out_vec);
        line += stride;
    }
}

/// Unit-scope single-pass online softmax product microkernel.
///
/// # Assumptions
///
/// Every dimension in `dims` belongs to `scores.space()` and `values.space()` with matching
/// extent and is absent from `out.space()`.
///
/// # Guarantees
///
/// Writes `out = sum_{k in dims} softmax(scores) * values` in a single numerically stable pass.
#[cube]
pub fn unit_online_softmax_product_microkernel(
    scores: &Tile,
    values: &Tile,
    out: &mut Tile,
    #[comptime] dims: Vec<Dimension>,
) {
    online_softmax_product_strided(scores, values, out, dims, UNIT_START, UNIT_STRIDE);
}

/// Plane-scope single-pass online softmax product microkernel.
///
/// # Assumptions
///
/// - Every dimension in `dims` belongs to `scores.space()` and `values.space()` with matching
///   extent and is absent from `out.space()`.
/// - Only one plane writes to `out`.
///
/// # Guarantees
///
/// Writes `out = sum_{k in dims} softmax(scores) * values` in a single numerically stable pass.
#[cube]
pub fn plane_online_softmax_product_microkernel(
    scores: &Tile,
    values: &Tile,
    out: &mut Tile,
    #[comptime] dims: Vec<Dimension>,
) {
    online_softmax_product_strided(
        scores,
        values,
        out,
        dims,
        UNIT_POS_PLANE as usize,
        PLANE_DIM as usize,
    );
}

/// Cube-scope single-pass online softmax product microkernel.
///
/// # Assumptions
///
/// Every dimension in `dims` belongs to `scores.space()` and `values.space()` with matching
/// extent and is absent from `out.space()`.
///
/// # Guarantees
///
/// Writes `out = sum_{k in dims} softmax(scores) * values` in a single numerically stable pass.
#[cube]
pub fn cube_online_softmax_product_microkernel(
    scores: &Tile,
    values: &Tile,
    out: &mut Tile,
    #[comptime] dims: Vec<Dimension>,
) {
    online_softmax_product_strided(
        scores,
        values,
        out,
        dims,
        UNIT_POS as usize,
        CUBE_DIM as usize,
    );
}

/// Compile-time facade for elementary reduction microkernels (`Unit`, `Plane`, `Cube`).
#[derive(CubeType, Debug, Clone, PartialEq, Eq, Hash)]
pub struct ReduceMicrokernel {
    #[cube(comptime)]
    pub algebra: ReductionAlgebra,
    #[cube(comptime)]
    pub dims: Vec<Dimension>,
}

impl ReduceMicrokernel {
    /// Construct a [`ReduceMicrokernel`] facade.
    pub fn new(algebra: ReductionAlgebra, dims: Vec<Dimension>) -> Self {
        Self { algebra, dims }
    }
}

#[cube]
impl ReduceMicrokernel {
    /// Construct a device-side facade handle from comptime configuration `config`.
    pub fn from_comptime(#[comptime] config: ReduceMicrokernel) -> Self {
        ReduceMicrokernel {
            algebra: comptime!(config.algebra),
            dims: comptime!(config.dims.clone()),
        }
    }

    /// Execute the reduction within one unit.
    pub fn run_unit(&self, input: &Tile, out: &mut Tile) {
        unit_reduce_microkernel(
            input,
            out,
            comptime!(self.algebra),
            comptime!(self.dims.clone()),
        );
    }

    /// Execute the reduction across one plane.
    pub fn run_plane(&self, input: &Tile, out: &mut Tile) {
        plane_reduce_microkernel(
            input,
            out,
            comptime!(self.algebra),
            comptime!(self.dims.clone()),
        );
    }

    /// Execute the reduction across one cube.
    pub fn run_cube(&self, input: &Tile, out: &mut Tile) {
        cube_reduce_microkernel(
            input,
            out,
            comptime!(self.algebra),
            comptime!(self.dims.clone()),
        );
    }
}
