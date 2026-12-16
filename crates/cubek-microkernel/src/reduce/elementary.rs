//! Single-task elementary reduction microkernels (`Unit`, `Plane`, `Cube`) parameterized by
//! [`ReductionAlgebra`].

use cubecl::tile::{Dimension, Monoid, Tile};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_std::expr::ReductionAlgebra;

use crate::map::base::{extract_lane, insert_lane, row_major_strides};
use crate::scan::{monoid_combine_f32, monoid_identity_f32};

/// Strided elementary reduction over `dims`, distributing output cells across `(start, stride)`.
#[allow(
    clippy::needless_range_loop,
    reason = "cube #[unroll] loops require integer range iteration"
)]
#[cube]
fn reduce_strided(
    input: &Tile,
    out: &mut Tile,
    #[comptime] algebra: ReductionAlgebra,
    #[comptime] dims: Vec<Dimension>,
    start: usize,
    stride: usize,
) {
    let define!(InE) = input.element();
    let define!(OutE) = out.element();
    let size!(InW) = input.vector_size();
    let size!(OutW) = out.vector_size();

    let in_space = input.space();
    let out_space = out.space();
    let in_strides = comptime!(row_major_strides(&in_space));
    let out_strides = comptime!(row_major_strides(&out_space));
    let out_cells = comptime!(out_space.cells().max(1));

    let r_count = comptime!(dims.len());
    let r_total = comptime!(
        dims.iter()
            .map(|&d| in_space.extent(d).max(1))
            .product::<usize>()
    );
    let r_strides = comptime!({
        let mut s = vec![1usize; dims.len()];
        let mut acc = 1usize;
        for i in (0..dims.len()).rev() {
            s[i] = acc;
            acc *= in_space.extent(dims[i]).max(1);
        }
        s
    });

    let in_view = input.flat::<InE, InW>();
    let mut out_view = out.flat_mut::<OutE, OutW>();

    let mut out_idx = start;
    while out_idx < out_cells {
        let mut in_base = 0usize;
        let in_rank = comptime!(in_space.rank());
        #[unroll]
        for i in 0..in_rank {
            let dim = comptime!(in_space.dimension_at(i));
            let out_pos =
                comptime!((0..out_space.rank()).find(|&k| out_space.dimension_at(k) == dim));
            if comptime!(out_pos.is_some()) {
                let k = comptime!(out_pos.unwrap());
                let coord =
                    (out_idx / comptime!(out_strides[k])) % comptime!(out_space.extent(dim));
                in_base += coord * comptime!(in_strides[i]);
            }
        }

        let result = match comptime!(algebra) {
            ReductionAlgebra::Scalar(monoid) => {
                let mut acc = monoid_identity_f32(monoid);
                for r_flat in 0..r_total {
                    let mut in_off = in_base;
                    #[unroll]
                    for r in 0..r_count {
                        let rdim = comptime!(dims[r]);
                        let rext = comptime!(in_space.extent(rdim).max(1));
                        let r_coord = (r_flat / comptime!(r_strides[r])) % rext;
                        let in_pos = comptime!(
                            (0..in_space.rank()).find(|&i| in_space.dimension_at(i) == rdim)
                        );
                        if comptime!(in_pos.is_some()) {
                            in_off += r_coord * comptime!(in_strides[in_pos.unwrap()]);
                        }
                    }
                    let x = f32::cast_from(extract_lane::<InE, InW>(
                        in_view.read(in_off / InW::value()),
                        in_off % InW::value(),
                    ));
                    acc = monoid_combine_f32(monoid, acc, x);
                }
                acc
            }
            ReductionAlgebra::MaxAbs => {
                let mut acc = 0.0f32;
                for r_flat in 0..r_total {
                    let mut in_off = in_base;
                    #[unroll]
                    for r in 0..r_count {
                        let rdim = comptime!(dims[r]);
                        let rext = comptime!(in_space.extent(rdim).max(1));
                        let r_coord = (r_flat / comptime!(r_strides[r])) % rext;
                        let in_pos = comptime!(
                            (0..in_space.rank()).find(|&i| in_space.dimension_at(i) == rdim)
                        );
                        if comptime!(in_pos.is_some()) {
                            in_off += r_coord * comptime!(in_strides[in_pos.unwrap()]);
                        }
                    }
                    let x = f32::cast_from(extract_lane::<InE, InW>(
                        in_view.read(in_off / InW::value()),
                        in_off % InW::value(),
                    ));
                    acc = acc.max(x.abs());
                }
                acc
            }
            ReductionAlgebra::SumOfSquares => {
                let mut acc = 0.0f32;
                for r_flat in 0..r_total {
                    let mut in_off = in_base;
                    #[unroll]
                    for r in 0..r_count {
                        let rdim = comptime!(dims[r]);
                        let rext = comptime!(in_space.extent(rdim).max(1));
                        let r_coord = (r_flat / comptime!(r_strides[r])) % rext;
                        let in_pos = comptime!(
                            (0..in_space.rank()).find(|&i| in_space.dimension_at(i) == rdim)
                        );
                        if comptime!(in_pos.is_some()) {
                            in_off += r_coord * comptime!(in_strides[in_pos.unwrap()]);
                        }
                    }
                    let x = f32::cast_from(extract_lane::<InE, InW>(
                        in_view.read(in_off / InW::value()),
                        in_off % InW::value(),
                    ));
                    acc += x * x;
                }
                acc
            }
            ReductionAlgebra::ArgMax => {
                let mut best_val = f32::new(f64::NEG_INFINITY);
                let mut best_idx = 0u32;
                for r_flat in 0..r_total {
                    let mut in_off = in_base;
                    #[unroll]
                    for r in 0..r_count {
                        let rdim = comptime!(dims[r]);
                        let rext = comptime!(in_space.extent(rdim).max(1));
                        let r_coord = (r_flat / comptime!(r_strides[r])) % rext;
                        let in_pos = comptime!(
                            (0..in_space.rank()).find(|&i| in_space.dimension_at(i) == rdim)
                        );
                        if comptime!(in_pos.is_some()) {
                            in_off += r_coord * comptime!(in_strides[in_pos.unwrap()]);
                        }
                    }
                    let x = f32::cast_from(extract_lane::<InE, InW>(
                        in_view.read(in_off / InW::value()),
                        in_off % InW::value(),
                    ));
                    let better = x > best_val;
                    best_val = select(better, x, best_val);
                    best_idx = select(better, r_flat as u32, best_idx);
                }
                f32::cast_from(best_idx)
            }
            ReductionAlgebra::ArgMin => {
                let mut best_val = f32::new(f64::INFINITY);
                let mut best_idx = 0u32;
                for r_flat in 0..r_total {
                    let mut in_off = in_base;
                    #[unroll]
                    for r in 0..r_count {
                        let rdim = comptime!(dims[r]);
                        let rext = comptime!(in_space.extent(rdim).max(1));
                        let r_coord = (r_flat / comptime!(r_strides[r])) % rext;
                        let in_pos = comptime!(
                            (0..in_space.rank()).find(|&i| in_space.dimension_at(i) == rdim)
                        );
                        if comptime!(in_pos.is_some()) {
                            in_off += r_coord * comptime!(in_strides[in_pos.unwrap()]);
                        }
                    }
                    let x = f32::cast_from(extract_lane::<InE, InW>(
                        in_view.read(in_off / InW::value()),
                        in_off % InW::value(),
                    ));
                    let better = x < best_val;
                    best_val = select(better, x, best_val);
                    best_idx = select(better, r_flat as u32, best_idx);
                }
                f32::cast_from(best_idx)
            }
            ReductionAlgebra::OnlineSoftmax => {
                let mut m = f32::new(f64::NEG_INFINITY);
                let mut l = 0.0f32;
                for r_flat in 0..r_total {
                    let mut in_off = in_base;
                    #[unroll]
                    for r in 0..r_count {
                        let rdim = comptime!(dims[r]);
                        let rext = comptime!(in_space.extent(rdim).max(1));
                        let r_coord = (r_flat / comptime!(r_strides[r])) % rext;
                        let in_pos = comptime!(
                            (0..in_space.rank()).find(|&i| in_space.dimension_at(i) == rdim)
                        );
                        if comptime!(in_pos.is_some()) {
                            in_off += r_coord * comptime!(in_strides[in_pos.unwrap()]);
                        }
                    }
                    let x = f32::cast_from(extract_lane::<InE, InW>(
                        in_view.read(in_off / InW::value()),
                        in_off % InW::value(),
                    ));
                    let m_new = m.max(x);
                    let scale = select(
                        m == f32::new(f64::NEG_INFINITY),
                        0.0f32,
                        (m - m_new).exp(),
                    );
                    let term = select(
                        x == f32::new(f64::NEG_INFINITY),
                        0.0f32,
                        (x - m_new).exp(),
                    );
                    l = l * scale + term;
                    m = m_new;
                }
                m + l.ln()
            }
            ReductionAlgebra::Welford => {
                let mut count = 0.0f32;
                let mut mean = 0.0f32;
                let mut m2 = 0.0f32;
                for r_flat in 0..r_total {
                    let mut in_off = in_base;
                    #[unroll]
                    for r in 0..r_count {
                        let rdim = comptime!(dims[r]);
                        let rext = comptime!(in_space.extent(rdim).max(1));
                        let r_coord = (r_flat / comptime!(r_strides[r])) % rext;
                        let in_pos = comptime!(
                            (0..in_space.rank()).find(|&i| in_space.dimension_at(i) == rdim)
                        );
                        if comptime!(in_pos.is_some()) {
                            in_off += r_coord * comptime!(in_strides[in_pos.unwrap()]);
                        }
                    }
                    let x = f32::cast_from(extract_lane::<InE, InW>(
                        in_view.read(in_off / InW::value()),
                        in_off % InW::value(),
                    ));
                    count += 1.0f32;
                    let delta = x - mean;
                    mean += delta / count;
                    let delta2 = x - mean;
                    m2 += delta * delta2;
                }
                select(count > 0.0f32, m2 / count, 0.0f32)
            }
            ReductionAlgebra::OnlineSoftmaxProduct | ReductionAlgebra::TopK { .. } => {
                let mut acc = monoid_identity_f32(Monoid::Sum);
                for r_flat in 0..r_total {
                    let mut in_off = in_base;
                    #[unroll]
                    for r in 0..r_count {
                        let rdim = comptime!(dims[r]);
                        let rext = comptime!(in_space.extent(rdim).max(1));
                        let r_coord = (r_flat / comptime!(r_strides[r])) % rext;
                        let in_pos = comptime!(
                            (0..in_space.rank()).find(|&i| in_space.dimension_at(i) == rdim)
                        );
                        if comptime!(in_pos.is_some()) {
                            in_off += r_coord * comptime!(in_strides[in_pos.unwrap()]);
                        }
                    }
                    let x = f32::cast_from(extract_lane::<InE, InW>(
                        in_view.read(in_off / InW::value()),
                        in_off % InW::value(),
                    ));
                    acc += x;
                }
                acc
            }
        };

        let line = out_idx / OutW::value();
        let lane = out_idx % OutW::value();
        let out_w = OutW::value();
        let vec = if comptime!(out_w == 1) {
            Vector::<OutE, OutW>::empty()
        } else {
            out_view.read(line)
        };
        out_view.write(
            line,
            insert_lane::<OutE, OutW>(vec, lane, OutE::cast_from(result)),
        );

        out_idx += stride;
    }
}

/// Unit-scope single-task reduction microkernel.
#[cube]
pub fn unit_reduce_microkernel(
    input: &Tile,
    out: &mut Tile,
    #[comptime] algebra: ReductionAlgebra,
    #[comptime] dims: Vec<Dimension>,
) {
    reduce_strided(input, out, algebra, dims, 0usize, 1usize);
}

/// Plane-scope single-task reduction microkernel.
#[cube]
pub fn plane_reduce_microkernel(
    input: &Tile,
    out: &mut Tile,
    #[comptime] algebra: ReductionAlgebra,
    #[comptime] dims: Vec<Dimension>,
) {
    reduce_strided(
        input,
        out,
        algebra,
        dims,
        UNIT_POS_PLANE as usize,
        PLANE_DIM as usize,
    );
}

/// Cube-scope single-task reduction microkernel.
#[cube]
pub fn cube_reduce_microkernel(
    input: &Tile,
    out: &mut Tile,
    #[comptime] algebra: ReductionAlgebra,
    #[comptime] dims: Vec<Dimension>,
) {
    reduce_strided(
        input,
        out,
        algebra,
        dims,
        UNIT_POS as usize,
        CUBE_DIM as usize,
    );
}
