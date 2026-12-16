//! Single-task prefix scan microkernels (`Unit`, `Plane`, `Cube`) parameterized by [`Monoid`].

use cubecl::tile::{Dimension, Monoid, Space};
use cubecl::{self as cubecl, cube, prelude::*};

pub mod cube;
pub mod plane;
pub mod unit;

pub use cube::cube_scan_microkernel;
pub use plane::plane_scan_microkernel;
pub use unit::unit_scan_microkernel;

/// Identity value of `monoid` in `f32`.
#[cube]
pub(crate) fn monoid_identity_f32(#[comptime] monoid: Monoid) -> f32 {
    match comptime!(monoid) {
        Monoid::Sum => 0.0f32,
        Monoid::Prod => 1.0f32,
        Monoid::Max => f32::new(f64::NEG_INFINITY),
        Monoid::Min => f32::new(f64::INFINITY),
    }
}

/// Associative combine of `a` and `b` under `monoid` in `f32`.
#[cube]
pub(crate) fn monoid_combine_f32(#[comptime] monoid: Monoid, a: f32, b: f32) -> f32 {
    match comptime!(monoid) {
        Monoid::Sum => a + b,
        Monoid::Prod => a * b,
        Monoid::Max => a.max(b),
        Monoid::Min => a.min(b),
    }
}

/// Stride and extent of `dim` inside `space`, plus total outer slice count.
pub(crate) fn scan_geometry(space: &Space, dim: Dimension) -> (usize, usize, usize) {
    let rank = space.rank();
    let pos = (0..rank)
        .find(|&i| space.dimension_at(i) == dim)
        .unwrap_or(rank.saturating_sub(1));
    let dim_ext = space.extent(space.dimension_at(pos)).max(1);
    let mut inner_stride = 1usize;
    for i in (pos + 1)..rank {
        inner_stride *= space.extent(space.dimension_at(i)).max(1);
    }
    let outer_count = space.cells() / (dim_ext * inner_stride).max(1);
    (outer_count.max(1), dim_ext, inner_stride.max(1))
}
