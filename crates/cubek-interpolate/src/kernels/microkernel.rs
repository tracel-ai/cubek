//! `InterpolateMicrokernelSet`: plugs 2-D NHWC interpolation filters (`Nearest`, `Bilinear`,
//! `Bicubic`, `Lanczos3`) into `cubek-compose` as a `DomainTransform`.

use cubecl::prelude::*;
use cubecl::tile::{Region, Space, Tile};
use cubek_compose::{MicrokernelCall, MicrokernelSet, StandardMicrokernelSet, TileTable};
use cubek_std::scope::Scope as ExecScope;

use crate::definition::{InterpolateMode, NearestMode};
use crate::kernels::problem::{C, IH, IW, InterpolateTransform, OH, OW};

/// [`MicrokernelSet`] dispatching [`InterpolateTransform`] and delegating standard elementary calls.
pub struct InterpolateMicrokernelSet;

fn row_major_strides(space: &Space) -> Vec<usize> {
    let rank = space.rank();
    let mut strides = vec![1usize; rank];
    let mut acc = 1usize;
    for i in (0..rank).rev() {
        strides[i] = acc;
        acc = acc.saturating_mul(space.extent(space.dimension_at(i)).max(1));
    }
    strides
}

#[cube]
fn extract_lane<E: Numeric, W: Size>(vec: Vector<E, W>, lane: usize) -> E {
    let mut out = vec.extract(0usize);
    #[unroll]
    for i in 1..W::value() {
        out = select(lane == i, vec.extract(i), out);
    }
    out
}

#[cube]
fn cubic_conv1(x: f32) -> f32 {
    let a = -0.75f32;
    ((a + 2.0f32) * x - (a + 3.0f32)) * x * x + 1.0f32
}

#[cube]
fn cubic_conv2(x: f32) -> f32 {
    let a = -0.75f32;
    ((a * x - 5.0f32 * a) * x + 8.0f32 * a) * x - 4.0f32 * a
}

#[cube]
fn cubic_1d(x0: f32, x1: f32, x2: f32, x3: f32, t: f32) -> f32 {
    let c0 = cubic_conv2(t + 1.0f32);
    let c1 = cubic_conv1(t);
    let c2 = cubic_conv1(1.0f32 - t);
    let c3 = cubic_conv2(2.0f32 - t);
    x0 * c0 + x1 * c1 + x2 * c2 + x3 * c3
}

#[cube]
fn sinc_f32(x: f32) -> f32 {
    let ax = x.abs();
    let pi_x = ax * f32::new(core::f64::consts::PI);
    select(ax < f32::new(1e-8), 1.0f32, pi_x.sin() / pi_x)
}

#[cube]
fn lanczos3_w(x: f32) -> f32 {
    let ax = x.abs();
    select(ax < 3.0f32, sinc_f32(ax) * sinc_f32(ax / 3.0f32), 0.0f32)
}

#[cube]
fn clamp_i32_to_usize(v: i32, max_idx: usize) -> usize {
    let clamped_lo = select(v < 0i32, 0i32, v);
    let u = clamped_lo as usize;
    select(u > max_idx, max_idx, u)
}

#[cube]
fn frac_coord(
    out_coord: usize,
    #[comptime] in_size: usize,
    #[comptime] out_size: usize,
    #[comptime] align_corners: bool,
) -> f32 {
    if comptime!(align_corners) {
        let num = f32::cast_from(out_coord) * f32::new(in_size.saturating_sub(1) as f64);
        let den = f32::new(out_size.saturating_sub(1).max(1) as f64);
        num / den
    } else {
        let ratio = f32::new((in_size as f64) / (out_size as f64));
        (f32::cast_from(out_coord) + 0.5f32) * ratio - 0.5f32
    }
}

#[cube]
fn sample_f32<E: Numeric, InW: Size>(
    input: &Tile,
    ih: usize,
    iw: usize,
    local_c: usize,
    #[comptime] in_ih_stride: usize,
    #[comptime] in_iw_stride: usize,
    #[comptime] in_c_stride: usize,
) -> f32 {
    let in_view = input.flat::<E, InW>();
    let off = ih * in_ih_stride + iw * in_iw_stride + local_c * in_c_stride;
    f32::cast_from(extract_lane::<E, InW>(
        in_view.read(off / InW::value()),
        off % InW::value(),
    ))
}

#[cube]
fn interpolate_strided(
    region: &Region,
    input: &Tile,
    out: &mut Tile,
    #[comptime] transform: InterpolateTransform,
    start: usize,
    stride: usize,
) {
    let define!(E) = input.element();
    let size!(InW) = input.vector_size();
    let size!(OutW) = out.vector_size();

    let in_space = input.space();
    let out_space = out.space();
    let in_strides = comptime!(row_major_strides(&in_space));
    let out_strides = comptime!(row_major_strides(&out_space));
    let out_cells = comptime!(out_space.cells());
    let out_w = OutW::value();
    let total_lines = comptime!(out_cells.div_ceil(out_w));

    let oh_pos = comptime!((0..out_space.rank()).find(|&k| out_space.dimension_at(k) == OH).unwrap());
    let ow_pos = comptime!((0..out_space.rank()).find(|&k| out_space.dimension_at(k) == OW).unwrap());
    let c_pos = comptime!((0..out_space.rank()).find(|&k| out_space.dimension_at(k) == C).unwrap());

    let in_ih_pos = comptime!((0..in_space.rank()).find(|&k| in_space.dimension_at(k) == IH).unwrap());
    let in_iw_pos = comptime!((0..in_space.rank()).find(|&k| in_space.dimension_at(k) == IW).unwrap());
    let in_c_pos = comptime!((0..in_space.rank()).find(|&k| in_space.dimension_at(k) == C).unwrap());

    let oh_ext = comptime!(out_space.extent(OH));
    let ow_ext = comptime!(out_space.extent(OW));
    let c_ext = comptime!(out_space.extent(C));
    let max_ih = comptime!(transform.in_h.saturating_sub(1));
    let max_iw = comptime!(transform.in_w.saturating_sub(1));

    let oh_stride = comptime!(out_strides[oh_pos]);
    let ow_stride = comptime!(out_strides[ow_pos]);
    let c_stride = comptime!(out_strides[c_pos]);
    let in_ih_stride = comptime!(in_strides[in_ih_pos]);
    let in_iw_stride = comptime!(in_strides[in_iw_pos]);
    let in_c_stride = comptime!(in_strides[in_c_pos]);

    let oh_origin = region.origin(OH);
    let ow_origin = region.origin(OW);

    let mut out_view = out.flat_mut::<E, OutW>();

    let mut line = start;
    while line < total_lines {
        let mut out_vec = Vector::<E, OutW>::empty();
        #[unroll]
        for lane in 0..OutW::value() {
            let out_idx = line * OutW::value() + lane;
            if out_idx < out_cells {
                let local_oh = (out_idx / oh_stride) % oh_ext;
                let local_ow = (out_idx / ow_stride) % ow_ext;
                let local_c = (out_idx / c_stride) % c_ext;
                let global_oh = oh_origin + local_oh;
                let global_ow = ow_origin + local_ow;

                let val = match comptime!(transform.mode) {
                    InterpolateMode::Nearest(nearest_mode) => {
                        let (fy, fx) = match comptime!(nearest_mode) {
                            NearestMode::Floor => {
                                let y = (f32::cast_from(global_oh)
                                    * f32::new(transform.in_h as f64))
                                    / f32::new(transform.out_h as f64);
                                let x = (f32::cast_from(global_ow)
                                    * f32::new(transform.in_w as f64))
                                    / f32::new(transform.out_w as f64);
                                (y.floor(), x.floor())
                            }
                            NearestMode::Exact => {
                                let y = ((f32::cast_from(global_oh) + 0.5f32)
                                    * f32::new(transform.in_h as f64))
                                    / f32::new(transform.out_h as f64);
                                let x = ((f32::cast_from(global_ow) + 0.5f32)
                                    * f32::new(transform.in_w as f64))
                                    / f32::new(transform.out_w as f64);
                                (y.floor(), x.floor())
                            }
                        };
                        let ih = clamp_i32_to_usize(i32::cast_from(fy), max_ih);
                        let iw = clamp_i32_to_usize(i32::cast_from(fx), max_iw);
                        sample_f32::<E, InW>(
                            input,
                            ih,
                            iw,
                            local_c,
                            in_ih_stride,
                            in_iw_stride,
                            in_c_stride,
                        )
                    }
                    InterpolateMode::Bilinear => {
                        let fy = frac_coord(
                            global_oh,
                            comptime!(transform.in_h),
                            comptime!(transform.out_h),
                            comptime!(transform.align_corners),
                        );
                        let fx = frac_coord(
                            global_ow,
                            comptime!(transform.in_w),
                            comptime!(transform.out_w),
                            comptime!(transform.align_corners),
                        );
                        let y_floor = fy.floor();
                        let x_floor = fx.floor();
                        let wy = fy - y_floor;
                        let wx = fx - x_floor;
                        let yi = i32::cast_from(y_floor);
                        let xi = i32::cast_from(x_floor);
                        let y0 = clamp_i32_to_usize(yi, max_ih);
                        let y1 = clamp_i32_to_usize(yi + 1i32, max_ih);
                        let x0 = clamp_i32_to_usize(xi, max_iw);
                        let x1 = clamp_i32_to_usize(xi + 1i32, max_iw);

                        let v00 = sample_f32::<E, InW>(input, y0, x0, local_c, in_ih_stride, in_iw_stride, in_c_stride);
                        let v01 = sample_f32::<E, InW>(input, y0, x1, local_c, in_ih_stride, in_iw_stride, in_c_stride);
                        let v10 = sample_f32::<E, InW>(input, y1, x0, local_c, in_ih_stride, in_iw_stride, in_c_stride);
                        let v11 = sample_f32::<E, InW>(input, y1, x1, local_c, in_ih_stride, in_iw_stride, in_c_stride);

                        let top = v00 * (1.0f32 - wx) + v01 * wx;
                        let bot = v10 * (1.0f32 - wx) + v11 * wx;
                        top * (1.0f32 - wy) + bot * wy
                    }
                    InterpolateMode::Bicubic => {
                        let fy = frac_coord(
                            global_oh,
                            comptime!(transform.in_h),
                            comptime!(transform.out_h),
                            comptime!(transform.align_corners),
                        );
                        let fx = frac_coord(
                            global_ow,
                            comptime!(transform.in_w),
                            comptime!(transform.out_w),
                            comptime!(transform.align_corners),
                        );
                        let y_floor = fy.floor();
                        let x_floor = fx.floor();
                        let wy = fy - y_floor;
                        let wx = fx - x_floor;
                        let yi = i32::cast_from(y_floor);
                        let xi = i32::cast_from(x_floor);

                        let y0 = clamp_i32_to_usize(yi - 1i32, max_ih);
                        let y1 = clamp_i32_to_usize(yi, max_ih);
                        let y2 = clamp_i32_to_usize(yi + 1i32, max_ih);
                        let y3 = clamp_i32_to_usize(yi + 2i32, max_ih);
                        let x0 = clamp_i32_to_usize(xi - 1i32, max_iw);
                        let x1 = clamp_i32_to_usize(xi, max_iw);
                        let x2 = clamp_i32_to_usize(xi + 1i32, max_iw);
                        let x3 = clamp_i32_to_usize(xi + 2i32, max_iw);

                        let r0 = cubic_1d(
                            sample_f32::<E, InW>(input, y0, x0, local_c, in_ih_stride, in_iw_stride, in_c_stride),
                            sample_f32::<E, InW>(input, y0, x1, local_c, in_ih_stride, in_iw_stride, in_c_stride),
                            sample_f32::<E, InW>(input, y0, x2, local_c, in_ih_stride, in_iw_stride, in_c_stride),
                            sample_f32::<E, InW>(input, y0, x3, local_c, in_ih_stride, in_iw_stride, in_c_stride),
                            wx,
                        );
                        let r1 = cubic_1d(
                            sample_f32::<E, InW>(input, y1, x0, local_c, in_ih_stride, in_iw_stride, in_c_stride),
                            sample_f32::<E, InW>(input, y1, x1, local_c, in_ih_stride, in_iw_stride, in_c_stride),
                            sample_f32::<E, InW>(input, y1, x2, local_c, in_ih_stride, in_iw_stride, in_c_stride),
                            sample_f32::<E, InW>(input, y1, x3, local_c, in_ih_stride, in_iw_stride, in_c_stride),
                            wx,
                        );
                        let r2 = cubic_1d(
                            sample_f32::<E, InW>(input, y2, x0, local_c, in_ih_stride, in_iw_stride, in_c_stride),
                            sample_f32::<E, InW>(input, y2, x1, local_c, in_ih_stride, in_iw_stride, in_c_stride),
                            sample_f32::<E, InW>(input, y2, x2, local_c, in_ih_stride, in_iw_stride, in_c_stride),
                            sample_f32::<E, InW>(input, y2, x3, local_c, in_ih_stride, in_iw_stride, in_c_stride),
                            wx,
                        );
                        let r3 = cubic_1d(
                            sample_f32::<E, InW>(input, y3, x0, local_c, in_ih_stride, in_iw_stride, in_c_stride),
                            sample_f32::<E, InW>(input, y3, x1, local_c, in_ih_stride, in_iw_stride, in_c_stride),
                            sample_f32::<E, InW>(input, y3, x2, local_c, in_ih_stride, in_iw_stride, in_c_stride),
                            sample_f32::<E, InW>(input, y3, x3, local_c, in_ih_stride, in_iw_stride, in_c_stride),
                            wx,
                        );
                        cubic_1d(r0, r1, r2, r3, wy)
                    }
                    InterpolateMode::Lanczos3 => {
                        let fy = frac_coord(
                            global_oh,
                            comptime!(transform.in_h),
                            comptime!(transform.out_h),
                            comptime!(transform.align_corners),
                        );
                        let fx = frac_coord(
                            global_ow,
                            comptime!(transform.in_w),
                            comptime!(transform.out_w),
                            comptime!(transform.align_corners),
                        );
                        let yi = i32::cast_from(fy.floor());
                        let xi = i32::cast_from(fx.floor());
                        let in_h_i = comptime!(transform.in_h as i32);
                        let in_w_i = comptime!(transform.in_w as i32);

                        let mut acc = 0.0f32;
                        let mut wsum = 0.0f32;
                        for j in 0..6i32 {
                            let ry = yi - 2i32 + j;
                            if ry >= 0i32 && ry < in_h_i {
                                let wy = lanczos3_w(fy - f32::cast_from(ry));
                                for i in 0..6i32 {
                                    let rx = xi - 2i32 + i;
                                    if rx >= 0i32 && rx < in_w_i {
                                        let wx = lanczos3_w(fx - f32::cast_from(rx));
                                        let w = wy * wx;
                                        let s = sample_f32::<E, InW>(
                                            input,
                                            ry as usize,
                                            rx as usize,
                                            local_c,
                                            in_ih_stride,
                                            in_iw_stride,
                                            in_c_stride,
                                        );
                                        acc += s * w;
                                        wsum += w;
                                    }
                                }
                            }
                        }
                        select(wsum != 0.0f32, acc / wsum, 0.0f32)
                    }
                };

                out_vec.insert(lane, E::cast_from(val));
            }
        }
        out_view.write(line, out_vec);
        line += stride;
    }
}

#[cube]
impl MicrokernelSet<InterpolateTransform> for InterpolateMicrokernelSet {
    fn call(
        #[comptime] call: MicrokernelCall<InterpolateTransform>,
        region: &Region,
        tiles: &mut TileTable,
    ) {
        if comptime!(matches!(call, MicrokernelCall::Extension { .. })) {
            let (exec_scope, in_id, out_id, transform) = comptime!(match call {
                MicrokernelCall::Extension {
                    scope,
                    inputs,
                    outputs,
                    payload,
                } => (scope, inputs[0], outputs[0], payload),
                _ => unreachable!(),
            });
            let src = tiles.tile_cloned(in_id);
            let dst = tiles.tile_mut(out_id);
            match comptime!(exec_scope) {
                ExecScope::Unit | ExecScope::UnitGroup(_) => {
                    interpolate_strided(region, &src, dst, transform, 0usize, 1usize);
                }
                ExecScope::Plane | ExecScope::PlaneGroup(_) => {
                    interpolate_strided(
                        region,
                        &src,
                        dst,
                        transform,
                        UNIT_POS_PLANE as usize,
                        PLANE_DIM as usize,
                    );
                }
                ExecScope::Cube | ExecScope::CubeGroup(_) | ExecScope::Hypercube => {
                    interpolate_strided(
                        region,
                        &src,
                        dst,
                        transform,
                        UNIT_POS as usize,
                        CUBE_DIM as usize,
                    );
                }
            }
        } else {
            let std_call = comptime!(MicrokernelCall::Standard(
                call.into_standard().expect("non-extension call")
            ));
            StandardMicrokernelSet::call(std_call, region, tiles);
        }
    }
}
