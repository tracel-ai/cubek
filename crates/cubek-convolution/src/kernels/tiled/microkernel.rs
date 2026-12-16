//! `ConvMicrokernelSet`: plugs 1-D/2-D/3-D direct/grouped/depthwise convolution (`Forward`,
//! `BackwardData`, `BackwardWeight`) into `cubek-compose` as a `DomainTransform`, delegating
//! standard elementary calls (such as fused bias `Map(Add)` or activations) to
//! `StandardMicrokernelSet`.

use cubecl::prelude::*;
use cubecl::tile::{Region, Tile};
use cubek_compose::{MicrokernelCall, MicrokernelSet, StandardMicrokernelSet, TileTable};
use cubek_std::scope::Scope as ExecScope;

use crate::components::ConvolutionOperation;
use crate::kernels::tiled::problem::{ConvTransform, OUT_0, OUT_1};

/// [`MicrokernelSet`] dispatching [`ConvTransform`] and delegating all standard elementary calls.
pub struct ConvMicrokernelSet;

#[cube]
fn extract_lane<E: Numeric, W: Size>(vec: Vector<E, W>, lane: usize) -> E {
    let mut out = vec.extract(0usize);
    #[unroll]
    for i in 1..W::value() {
        out = select(lane == i, vec.extract(i), out);
    }
    out
}

#[allow(
    clippy::manual_is_multiple_of,
    reason = "usize::is_multiple_of is not expanded by #[cube]"
)]
#[cube]
fn conv_strided(
    region: &Region,
    lhs: &Tile,
    rhs: &Tile,
    out: &mut Tile,
    #[comptime] t: ConvTransform,
    start: usize,
    stride: usize,
) {
    let define!(LhsE) = lhs.element();
    let define!(RhsE) = rhs.element();
    let define!(OutE) = out.element();
    let size!(LhsW) = lhs.vector_size();
    let size!(RhsW) = rhs.vector_size();
    let size!(OutW) = out.vector_size();

    let out_space = out.space();
    let out_cells = comptime!(out_space.cells());
    let out_w = OutW::value();
    let total_lines = comptime!(out_cells.div_ceil(out_w));

    let out1_ext = comptime!(out_space.extent(OUT_1));
    let out0_origin = region.origin(OUT_0);
    let out1_origin = region.origin(OUT_1);

    let ci_g = comptime!(t.in_channels / t.groups);
    let co_g = comptime!(t.out_channels / t.groups);
    let in_s0 = comptime!(t.in_spatial[0]);
    let in_s1 = comptime!(t.in_spatial[1]);
    let in_s2 = comptime!(t.in_spatial[2]);
    let out_s0 = comptime!(t.out_spatial[0]);
    let out_s1 = comptime!(t.out_spatial[1]);
    let out_s2 = comptime!(t.out_spatial[2]);
    let k0 = comptime!(t.kernel[0]);
    let k1 = comptime!(t.kernel[1]);
    let k2 = comptime!(t.kernel[2]);
    let st0 = comptime!(t.stride[0]);
    let st1 = comptime!(t.stride[1]);
    let st2 = comptime!(t.stride[2]);
    let p0 = comptime!(t.padding[0]);
    let p1 = comptime!(t.padding[1]);
    let p2 = comptime!(t.padding[2]);
    let d0 = comptime!(t.dilation[0]);
    let d1 = comptime!(t.dilation[1]);
    let d2 = comptime!(t.dilation[2]);

    let lhs_view = lhs.flat::<LhsE, LhsW>();
    let rhs_view = rhs.flat::<RhsE, RhsW>();
    let mut out_view = out.flat_mut::<OutE, OutW>();

    let mut line = start;
    while line < total_lines {
        let mut out_vec = Vector::<OutE, OutW>::empty();
        #[unroll]
        for lane in 0..OutW::value() {
            let out_idx = line * OutW::value() + lane;
            if out_idx < out_cells {
                let g_row = out0_origin + (out_idx / out1_ext);
                let g_col = out1_origin + (out_idx % out1_ext);

                let acc = match comptime!(t.operation) {
                    ConvolutionOperation::Forward => {
                        let co = g_col;
                        let group = co / co_g;
                        let ci_base = group * ci_g;
                        let os2 = g_row % out_s2;
                        let rem = g_row / out_s2;
                        let os1 = rem % out_s1;
                        let rem = rem / out_s1;
                        let os0 = rem % out_s0;
                        let b = rem / out_s0;

                        let mut sum = 0.0f32;
                        for kk0 in 0..k0 {
                            let h0 = os0 * st0 + kk0 * d0;
                            if h0 >= p0 && h0 - p0 < in_s0 {
                                let i0 = h0 - p0;
                                for kk1 in 0..k1 {
                                    let h1 = os1 * st1 + kk1 * d1;
                                    if h1 >= p1 && h1 - p1 < in_s1 {
                                        let i1 = h1 - p1;
                                        for kk2 in 0..k2 {
                                            let h2 = os2 * st2 + kk2 * d2;
                                            if h2 >= p2 && h2 - p2 < in_s2 {
                                                let i2 = h2 - p2;
                                                let in_spatial_idx =
                                                    ((b * in_s0 + i0) * in_s1 + i1) * in_s2 + i2;
                                                let w_spatial_idx =
                                                    ((co * k0 + kk0) * k1 + kk1) * k2 + kk2;
                                                for ci_off in 0..ci_g {
                                                    let in_off =
                                                        in_spatial_idx * comptime!(t.in_channels)
                                                            + ci_base
                                                            + ci_off;
                                                    let w_off = w_spatial_idx * ci_g + ci_off;
                                                    let a = f32::cast_from(extract_lane::<
                                                        LhsE,
                                                        LhsW,
                                                    >(
                                                        lhs_view.read(in_off / LhsW::value()),
                                                        in_off % LhsW::value(),
                                                    ));
                                                    let w = f32::cast_from(extract_lane::<
                                                        RhsE,
                                                        RhsW,
                                                    >(
                                                        rhs_view.read(w_off / RhsW::value()),
                                                        w_off % RhsW::value(),
                                                    ));
                                                    sum += a * w;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        sum
                    }
                    ConvolutionOperation::BackwardData
                    | ConvolutionOperation::ForwardTransposed => {
                        let ci = g_col;
                        let group = ci / ci_g;
                        let ci_off = ci % ci_g;
                        let co_base = group * co_g;
                        let i2 = g_row % in_s2;
                        let rem = g_row / in_s2;
                        let i1 = rem % in_s1;
                        let rem = rem / in_s1;
                        let i0 = rem % in_s0;
                        let b = rem / in_s0;

                        let mut sum = 0.0f32;
                        for kk0 in 0..k0 {
                            let num0 = i0 + p0;
                            if num0 >= kk0 * d0 {
                                let diff0 = num0 - kk0 * d0;
                                if diff0 % st0 == 0usize {
                                    let os0 = diff0 / st0;
                                    if os0 < out_s0 {
                                        for kk1 in 0..k1 {
                                            let num1 = i1 + p1;
                                            if num1 >= kk1 * d1 {
                                                let diff1 = num1 - kk1 * d1;
                                                if diff1 % st1 == 0usize {
                                                    let os1 = diff1 / st1;
                                                    if os1 < out_s1 {
                                                        for kk2 in 0..k2 {
                                                            let num2 = i2 + p2;
                                                            if num2 >= kk2 * d2 {
                                                                let diff2 = num2 - kk2 * d2;
                                                                if diff2 % st2 == 0usize {
                                                                    let os2 = diff2 / st2;
                                                                    if os2 < out_s2 {
                                                                        let og_spatial_idx =
                                                                            ((b * out_s0 + os0)
                                                                                * out_s1
                                                                                + os1)
                                                                                * out_s2
                                                                                + os2;
                                                                        for co_off in 0..co_g {
                                                                            let co = co_base + co_off;
                                                                            let og_off =
                                                                                og_spatial_idx
                                                                                    * comptime!(
                                                                                        t.out_channels
                                                                                    )
                                                                                    + co;
                                                                            let w_off = (((co * k0
                                                                                + kk0)
                                                                                * k1
                                                                                + kk1)
                                                                                * k2
                                                                                + kk2)
                                                                                * ci_g
                                                                                + ci_off;
                                                                            let g = f32::cast_from(
                                                                                extract_lane::<
                                                                                    LhsE,
                                                                                    LhsW,
                                                                                >(
                                                                                    lhs_view.read(
                                                                                        og_off
                                                                                            / LhsW::value(),
                                                                                    ),
                                                                                    og_off
                                                                                        % LhsW::value(),
                                                                                ),
                                                                            );
                                                                            let w = f32::cast_from(
                                                                                extract_lane::<
                                                                                    RhsE,
                                                                                    RhsW,
                                                                                >(
                                                                                    rhs_view.read(
                                                                                        w_off
                                                                                            / RhsW::value(),
                                                                                    ),
                                                                                    w_off
                                                                                        % RhsW::value(),
                                                                                ),
                                                                            );
                                                                            sum += g * w;
                                                                        }
                                                                    }
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        sum
                    }
                    ConvolutionOperation::BackwardWeight => {
                        let ci_off = g_col;
                        let kk2 = g_row % k2;
                        let rem = g_row / k2;
                        let kk1 = rem % k1;
                        let rem = rem / k1;
                        let kk0 = rem % k0;
                        let co = rem / k0;
                        let group = co / co_g;
                        let ci = group * ci_g + ci_off;

                        let mut sum = 0.0f32;
                        for b in 0..comptime!(t.batch) {
                            for os0 in 0..out_s0 {
                                let h0 = os0 * st0 + kk0 * d0;
                                if h0 >= p0 && h0 - p0 < in_s0 {
                                    let i0 = h0 - p0;
                                    for os1 in 0..out_s1 {
                                        let h1 = os1 * st1 + kk1 * d1;
                                        if h1 >= p1 && h1 - p1 < in_s1 {
                                            let i1 = h1 - p1;
                                            for os2 in 0..out_s2 {
                                                let h2 = os2 * st2 + kk2 * d2;
                                                if h2 >= p2 && h2 - p2 < in_s2 {
                                                    let i2 = h2 - p2;
                                                    let in_off = (((b * in_s0 + i0) * in_s1 + i1)
                                                        * in_s2
                                                        + i2)
                                                        * comptime!(t.in_channels)
                                                        + ci;
                                                    let og_off = (((b * out_s0 + os0) * out_s1
                                                        + os1)
                                                        * out_s2
                                                        + os2)
                                                        * comptime!(t.out_channels)
                                                        + co;
                                                    let a = f32::cast_from(extract_lane::<
                                                        LhsE,
                                                        LhsW,
                                                    >(
                                                        lhs_view.read(in_off / LhsW::value()),
                                                        in_off % LhsW::value(),
                                                    ));
                                                    let g = f32::cast_from(extract_lane::<
                                                        RhsE,
                                                        RhsW,
                                                    >(
                                                        rhs_view.read(og_off / RhsW::value()),
                                                        og_off % RhsW::value(),
                                                    ));
                                                    sum += a * g;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        sum
                    }
                };

                out_vec.insert(lane, OutE::cast_from(acc));
            }
        }
        out_view.write(line, out_vec);
        line += stride;
    }
}

#[cube]
impl MicrokernelSet<ConvTransform> for ConvMicrokernelSet {
    fn call(
        #[comptime] call: MicrokernelCall<ConvTransform>,
        region: &Region,
        tiles: &mut TileTable,
    ) {
        if comptime!(matches!(call, MicrokernelCall::Extension { .. })) {
            let (exec_scope, lhs_id, rhs_id, out_id, transform) = comptime!(match call {
                MicrokernelCall::Extension {
                    scope,
                    inputs,
                    outputs,
                    payload,
                } => (scope, inputs[0], inputs[1], outputs[0], payload),
                _ => unreachable!(),
            });
            let lhs = tiles.tile_cloned(lhs_id);
            let rhs = tiles.tile_cloned(rhs_id);
            let dst = tiles.tile_mut(out_id);
            match comptime!(exec_scope) {
                ExecScope::Unit | ExecScope::UnitGroup(_) => {
                    conv_strided(region, &lhs, &rhs, dst, transform, 0usize, 1usize);
                }
                ExecScope::Plane | ExecScope::PlaneGroup(_) => {
                    conv_strided(
                        region,
                        &lhs,
                        &rhs,
                        dst,
                        transform,
                        UNIT_POS_PLANE as usize,
                        PLANE_DIM as usize,
                    );
                }
                ExecScope::Cube | ExecScope::CubeGroup(_) | ExecScope::Hypercube => {
                    conv_strided(
                        region,
                        &lhs,
                        &rhs,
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
