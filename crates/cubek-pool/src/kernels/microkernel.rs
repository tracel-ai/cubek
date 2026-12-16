//! `PoolMicrokernelSet`: plugs 2-D NHWC max pooling into `cubek-compose` as a `DomainTransform`
//! while delegating all standard elementary calls to `StandardMicrokernelSet`.

use cubecl::ir::ElemType;
use cubecl::prelude::*;
use cubecl::tile::{Region, Space, Tile};
use cubek_compose::{MicrokernelCall, MicrokernelSet, StandardMicrokernelSet, TileTable};
use cubek_std::scope::Scope as ExecScope;

use crate::kernels::problem::{C, IH, IW, MaxPool2dTransform, OH, OW};

/// [`MicrokernelSet`] dispatching [`MaxPool2dTransform`] and delegating standard elementary calls.
pub struct PoolMicrokernelSet;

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
fn max_pool2d_strided(
    region: &Region,
    input: &Tile,
    out: &mut Tile,
    #[comptime] transform: MaxPool2dTransform,
    start: usize,
    stride: usize,
) {
    let elem = input.element();
    let define!(E) = elem;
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
    let ih_ext = comptime!(in_space.extent(IH));
    let iw_ext = comptime!(in_space.extent(IW));

    let oh_stride = comptime!(out_strides[oh_pos]);
    let ow_stride = comptime!(out_strides[ow_pos]);
    let c_stride = comptime!(out_strides[c_pos]);
    let in_ih_stride = comptime!(in_strides[in_ih_pos]);
    let in_iw_stride = comptime!(in_strides[in_iw_pos]);
    let in_c_stride = comptime!(in_strides[in_c_pos]);

    let oh_origin = region.origin(OH);
    let ow_origin = region.origin(OW);

    let in_view = input.flat::<E, InW>();
    let mut out_view = out.flat_mut::<E, OutW>();
    let is_float = comptime!(matches!(elem, ElemType::Float(_)));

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

                let mut best = if comptime!(is_float) {
                    E::cast_from(f32::new(f64::NEG_INFINITY))
                } else {
                    E::min_value()
                };
                let mut saw_nan = false;

                for kh in 0..comptime!(transform.kernel_h) {
                    let h_num = global_oh * comptime!(transform.stride_h)
                        + kh * comptime!(transform.dilation_h);
                    if h_num >= comptime!(transform.pad_h) {
                        let ih = h_num - comptime!(transform.pad_h);
                        if ih < ih_ext {
                            for kw in 0..comptime!(transform.kernel_w) {
                                let w_num = global_ow * comptime!(transform.stride_w)
                                    + kw * comptime!(transform.dilation_w);
                                if w_num >= comptime!(transform.pad_w) {
                                    let iw = w_num - comptime!(transform.pad_w);
                                    if iw < iw_ext {
                                        let in_off = ih * in_ih_stride
                                            + iw * in_iw_stride
                                            + local_c * in_c_stride;
                                        let v = extract_lane::<E, InW>(
                                            in_view.read(in_off / InW::value()),
                                            in_off % InW::value(),
                                        );
                                        if comptime!(is_float) {
                                            #[allow(
                                                clippy::eq_op,
                                                reason = "IEEE-754 NaN check inside #[cube]"
                                            )]
                                            let v_nan = v != v;
                                            let better = v_nan || (!saw_nan && v > best);
                                            best = select(better, v, best);
                                            saw_nan = saw_nan || v_nan;
                                        } else {
                                            best = select(v > best, v, best);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                out_vec.insert(lane, best);
            }
        }
        out_view.write(line, out_vec);
        line += stride;
    }
}

#[cube]
impl MicrokernelSet<MaxPool2dTransform> for PoolMicrokernelSet {
    fn call(
        #[comptime] call: MicrokernelCall<MaxPool2dTransform>,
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
                    max_pool2d_strided(region, &src, dst, transform, 0usize, 1usize);
                }
                ExecScope::Plane | ExecScope::PlaneGroup(_) => {
                    max_pool2d_strided(
                        region,
                        &src,
                        dst,
                        transform,
                        UNIT_POS_PLANE as usize,
                        PLANE_DIM as usize,
                    );
                }
                ExecScope::Cube | ExecScope::CubeGroup(_) | ExecScope::Hypercube => {
                    max_pool2d_strided(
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
