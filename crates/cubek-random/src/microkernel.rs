//! `RandomMicrokernelSet`: plugs stateless counter-based PRNG draws into `cubek-compose` as a
//! `DomainTransform` while delegating all standard elementary calls to `StandardMicrokernelSet`.

use cubecl::prelude::*;
use cubecl::tile::{Region, Tile};
use cubek_compose::{MicrokernelCall, MicrokernelSet, StandardMicrokernelSet, TileTable};
use cubek_std::scope::Scope as ExecScope;

use crate::problem::{RandomTransform, VALUES};

/// [`MicrokernelSet`] dispatching [`RandomTransform`] draws and delegating standard calls.
pub struct RandomMicrokernelSet;

/// Stateless counter-based 32-bit PCG/Murmur mix producing high-quality independent bits per index.
#[cube]
fn mix_u32(x: u32, key: u32) -> u32 {
    let mut h = x ^ key;
    h *= 0x85eb_ca6bu32;
    h ^= h >> 13u32;
    h *= 0xc2b2_ae35u32;
    h ^= h >> 16u32;
    h
}

/// Convert a 32-bit hash into a uniform `f32` strictly inside `[0.0, 1.0)`.
#[cube]
fn hash_to_unit_f32(bits: u32) -> f32 {
    // Take top 24 bits and multiply by 2^-24 so result is in [0, 1 - 2^-24].
    let top24 = bits >> 8u32;
    f32::cast_from(top24) * f32::new(1.0 / 16_777_216.0)
}

#[cube]
fn draw_strided(
    region: &Region,
    scalars: &Sequence<f32>,
    out: &mut Tile,
    #[comptime] transform: RandomTransform,
    start: usize,
    stride: usize,
) {
    let define!(OutE) = out.element();
    let size!(OutW) = out.vector_size();
    let out_space = out.space();
    let total_cells = comptime!(out_space.cells());
    let out_w = OutW::value();
    let total_lines = comptime!(total_cells.div_ceil(out_w));

    let origin = region.origin(VALUES);
    let seed0 = u32::cast_from(*scalars.index(0usize));
    let seed1 = u32::cast_from(*scalars.index(1usize));
    let param0 = *scalars.index(2usize);
    let param1 = *scalars.index(3usize);

    let mut out_view = out.flat_mut::<OutE, OutW>();
    let mut line = start;
    while line < total_lines {
        let mut out_vec = Vector::<OutE, OutW>::empty();
        #[unroll]
        for lane in 0..OutW::value() {
            let local_idx = line * OutW::value() + lane;
            if local_idx < total_cells {
                let global_idx = (origin + local_idx) as u32;
                let h1 = mix_u32(global_idx * 2u32, seed0 ^ 0x9e37_79b9u32);
                let h1 = mix_u32(h1, seed1 ^ 0x243f_6a88u32);
                let u1 = hash_to_unit_f32(h1);

                let val = match comptime!(transform) {
                    RandomTransform::Uniform => {
                        let span = param1 - param0;
                        let drawn = param0 + u1 * span;
                        // Clamp strictly below upper bound in case of float rounding near 1.0.
                        select(drawn < param1, drawn, param0)
                    }
                    RandomTransform::Normal => {
                        let h2 = mix_u32(
                            global_idx * 2u32 + 1u32,
                            seed1 ^ 0x7f4a_7c15u32,
                        );
                        let h2 = mix_u32(h2, seed0 ^ 0x85a3_08d3u32);
                        let u2 = hash_to_unit_f32(h2);
                        // Ensure u1_safe > 0 so ln(u1_safe) is always finite.
                        let u1_safe = u1.max(f32::new(1.0 / 16_777_216.0));
                        let r = (f32::new(-2.0) * u1_safe.ln()).sqrt();
                        let theta = f32::new(core::f64::consts::TAU) * u2;
                        param0 + param1 * r * theta.cos()
                    }
                    RandomTransform::Bernoulli => select(u1 < param0, 1.0f32, 0.0f32),
                };

                out_vec.insert(lane, OutE::cast_from(val));
            }
        }
        out_view.write(line, out_vec);
        line += stride;
    }
}

#[cube]
impl MicrokernelSet<RandomTransform> for RandomMicrokernelSet {
    fn call(
        #[comptime] call: MicrokernelCall<RandomTransform>,
        region: &Region,
        tiles: &mut TileTable,
    ) {
        if comptime!(matches!(call, MicrokernelCall::Extension { .. })) {
            let (exec_scope, out_id, transform) = comptime!(match call {
                MicrokernelCall::Extension {
                    scope,
                    outputs,
                    payload,
                    ..
                } => (scope, outputs[0], payload),
                _ => unreachable!(),
            });
            let scalars = tiles.scalars().clone();
            let dst = tiles.tile_mut(out_id);
            match comptime!(exec_scope) {
                ExecScope::Unit | ExecScope::UnitGroup(_) => {
                    draw_strided(region, &scalars, dst, transform, 0usize, 1usize);
                }
                ExecScope::Plane | ExecScope::PlaneGroup(_) => {
                    draw_strided(
                        region,
                        &scalars,
                        dst,
                        transform,
                        UNIT_POS_PLANE as usize,
                        PLANE_DIM as usize,
                    );
                }
                ExecScope::Cube | ExecScope::CubeGroup(_) | ExecScope::Hypercube => {
                    draw_strided(
                        region,
                        &scalars,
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
