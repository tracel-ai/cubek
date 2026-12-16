//! Shared tile coordinate projection, lane access, and scalar algebra helpers used across
//! elementary microkernels.

use cubecl::tile::{Dimension, Monoid, Semiring, Space};
use cubecl::{self as cubecl, cube, prelude::*};

/// Starting line index for single-unit strided loops.
pub const UNIT_START: usize = 0;

/// Line stride for single-unit strided loops.
pub const UNIT_STRIDE: usize = 1;

/// Compute row-major strides for every dimension of `space`.
pub fn row_major_strides(space: &Space) -> Vec<usize> {
    let rank = space.rank();
    let mut strides = vec![1usize; rank];
    let mut acc = 1usize;
    for i in (0..rank).rev() {
        strides[i] = acc;
        acc = acc.saturating_mul(space.extent(space.dimension_at(i)).max(1));
    }
    strides
}

/// Compute row-major strides and total cell count over `dims` using extents from `space`.
pub fn subspace_strides(space: &Space, dims: &[Dimension]) -> (Vec<usize>, usize) {
    let mut strides = vec![1usize; dims.len()];
    let mut total = 1usize;
    for i in (0..dims.len()).rev() {
        strides[i] = total;
        total = total.saturating_mul(space.extent(dims[i]).max(1));
    }
    (strides, total)
}

/// Extract runtime `lane` from `vec` via unrolled branchless `select`s.
#[cube]
pub fn extract_lane<E: Numeric, W: Size>(vec: Vector<E, W>, lane: usize) -> E {
    let mut out = vec.extract(0usize);
    #[unroll]
    for i in 1..W::value() {
        out = select(lane == i, vec.extract(i), out);
    }
    out
}

/// Write `val` at runtime `lane` of `vec` via unrolled branchless `select`s.
#[cube]
pub fn insert_lane<E: Numeric, W: Size>(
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

/// Identity value of `monoid` in `f32`.
#[cube]
pub fn monoid_identity_f32(#[comptime] monoid: Monoid) -> f32 {
    match comptime!(monoid) {
        Monoid::Sum => 0.0f32,
        Monoid::Prod => 1.0f32,
        Monoid::Max => f32::new(f64::NEG_INFINITY),
        Monoid::Min => f32::new(f64::INFINITY),
    }
}

/// Associative combine of `a` and `b` under `monoid` in `f32`.
#[cube]
pub fn monoid_combine_f32(#[comptime] monoid: Monoid, a: f32, b: f32) -> f32 {
    match comptime!(monoid) {
        Monoid::Sum => a + b,
        Monoid::Prod => a * b,
        Monoid::Max => a.max(b),
        Monoid::Min => a.min(b),
    }
}

/// Multiplicative combine of `a` and `b` under `semiring` in `f32`.
#[cube]
pub fn semiring_mul_f32(#[comptime] semiring: Semiring, a: f32, b: f32) -> f32 {
    match comptime!(semiring) {
        Semiring::SumProd => a * b,
        Semiring::MinSum | Semiring::MaxSum => a + b,
    }
}

/// Project flat element `out_idx` in `out_space` onto the base flat offset in `in_space`,
/// clamping extent-1 broadcast dimensions to coordinate `0`.
#[allow(
    clippy::needless_range_loop,
    reason = "cube #[unroll] loops require integer range iteration"
)]
#[cube]
pub fn project_base_offset(
    out_idx: usize,
    #[comptime] out_space: Space,
    #[comptime] in_space: Space,
) -> usize {
    let out_strides = comptime!(row_major_strides(&out_space));
    let in_strides = comptime!(row_major_strides(&in_space));
    let in_rank = comptime!(in_space.rank());
    let mut base = 0usize;
    #[unroll]
    for i in 0..in_rank {
        let dim = comptime!(in_space.dimension_at(i));
        let in_stride = comptime!(in_strides[i]);
        let in_ext = comptime!(in_space.extent(dim));
        let out_pos = comptime!((0..out_space.rank()).find(|&k| out_space.dimension_at(k) == dim));
        base += project_dim_contribution(
            out_idx,
            comptime!(out_pos),
            comptime!(out_pos.map_or(1, |k| out_strides[k])),
            comptime!(out_pos.map_or(1, |_| out_space.extent(dim))),
            in_ext,
            in_stride,
        );
    }
    base
}

#[cube]
fn project_dim_contribution(
    out_idx: usize,
    #[comptime] out_pos: Option<usize>,
    #[comptime] out_stride: usize,
    #[comptime] out_ext: usize,
    #[comptime] in_ext: usize,
    #[comptime] in_stride: usize,
) -> usize {
    if comptime!(out_pos.is_some()) {
        let coord = (out_idx / out_stride) % out_ext;
        select(in_ext <= 1usize, 0usize, coord) * in_stride
    } else {
        usize::new(0)
    }
}

/// Add the offset of flat subspace index `sub_flat` across `dims` onto `base` inside `in_space`.
#[allow(
    clippy::needless_range_loop,
    reason = "cube #[unroll] loops require integer range iteration"
)]
#[cube]
pub fn advance_along_dims(
    base: usize,
    sub_flat: usize,
    #[comptime] ref_space: Space,
    #[comptime] in_space: Space,
    #[comptime] dims: Vec<Dimension>,
) -> usize {
    let in_strides = comptime!(row_major_strides(&in_space));
    let (sub_strides, _) = comptime!(subspace_strides(&ref_space, &dims));
    let dim_count = comptime!(dims.len());
    let mut offset = base;
    #[unroll]
    for d in 0..dim_count {
        let dim = comptime!(dims[d]);
        let ref_ext = comptime!(ref_space.extent(dim).max(1));
        let sub_stride = comptime!(sub_strides[d]);
        let in_pos = comptime!((0..in_space.rank()).find(|&i| in_space.dimension_at(i) == dim));
        offset += dim_step_contribution(
            sub_flat,
            sub_stride,
            ref_ext,
            comptime!(in_pos),
            comptime!(in_pos.map_or(0, |p| in_strides[p])),
            comptime!(in_pos.map_or(1, |_| in_space.extent(dim))),
        );
    }
    offset
}

#[cube]
fn dim_step_contribution(
    sub_flat: usize,
    #[comptime] sub_stride: usize,
    #[comptime] ref_ext: usize,
    #[comptime] in_pos: Option<usize>,
    #[comptime] in_stride: usize,
    #[comptime] in_ext: usize,
) -> usize {
    if comptime!(in_pos.is_some()) {
        let coord = (sub_flat / sub_stride) % ref_ext;
        select(in_ext <= 1usize, 0usize, coord) * in_stride
    } else {
        usize::new(0)
    }
}
