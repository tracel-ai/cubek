//! Shared `#[cube]` execution helpers for attention backward-pass microkernels (unit, plane,
//! cube, hypercube, delta, and gradient-sum casts) across the four scope composition kernels.

use cubecl::tile::launch::{ServedDestination, ServedDestinationExpand};
use cubecl::tile::stage::Pipelining;
use cubecl::tile::{Partitioning, Tile};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::attention::{AttentionVisibility, G, VisibleKeys};
use cubek_microkernel::attention_backward::delta::plane::PlaneDeltaMicrokernel;
use cubek_microkernel::attention_backward::key_gradient::cube::CubeKeyGradientMicrokernel;
use cubek_microkernel::attention_backward::key_gradient::hypercube::HypercubeKeyGradientMicrokernel;
use cubek_microkernel::attention_backward::key_gradient::plane::PlaneKeyGradientMicrokernel;
use cubek_microkernel::attention_backward::key_gradient::unit::UnitKeyGradientMicrokernel;
use cubek_microkernel::attention_backward::query_gradient::cube::CubeQueryGradientMicrokernel;
use cubek_microkernel::attention_backward::query_gradient::plane::PlaneQueryGradientMicrokernel;
use cubek_microkernel::attention_backward::query_gradient::unit::UnitQueryGradientMicrokernel;

use crate::launch::kernels::attention::elem_of;
use crate::launch::operands::KernelOperands;
use crate::launch::raw_outputs::RawOutputs;
use crate::planning::AttentionBackwardMicrokernel;

/// Runs a unit-scope attention backward node.
#[cube]
pub fn run_unit_attention_backward<EA: Numeric, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    aux0: &ComptimeOption<Tile>,
    partitioning: &Partitioning,
    #[comptime] node: AttentionBackwardMicrokernel,
) {
    let define!(Sum) = elem_of::<EA>();
    match comptime!(node) {
        AttentionBackwardMicrokernel::UnitQueryGradient {
            microkernel,
            visibility,
        } => {
            run_unit_query_gradient::<Sum, D>(
                operands,
                served,
                aux0.as_ref().unwrap(),
                partitioning,
                microkernel,
                visibility,
            );
        }
        AttentionBackwardMicrokernel::UnitKeyGradient {
            microkernel,
            visibility,
        } => {
            run_unit_key_gradient::<Sum, D>(
                operands,
                served,
                aux0.as_ref().unwrap(),
                partitioning,
                microkernel,
                visibility,
            );
        }
        _ => {}
    }
}

#[cube]
fn run_unit_query_gradient<Sum: Float, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    delta: &Tile,
    partitioning: &Partitioning,
    #[comptime] microkernel: UnitQueryGradientMicrokernel,
    #[comptime] visibility: AttentionVisibility,
) {
    let q = operands.input0_tile(partitioning);
    let k = operands.input1_tile(partitioning);
    let v = operands.input2_tile(partitioning);
    let o = operands.input3_tile(partitioning);
    let d_o = operands.input4_tile(partitioning);
    let lse = operands.input5_tile(partitioning);
    let d_q = served.tile();
    let queries = operands.u32_scalar(0usize);
    let keys = operands.u32_scalar(1usize);
    let scale = operands.f32_scalar(0usize);

    let visible = VisibleKeys::of_keys(keys, queries, visibility);
    let bias = visible.bias::<Sum>(partitioning);
    for unit in partitioning {
        let steps = visible.key_steps(&unit, microkernel.seq_q(), microkernel.seq_kv());
        microkernel.runtime().query_gradient::<Sum>(
            &unit,
            &d_q.at(&unit),
            &delta.at(&unit),
            &q.at(&unit),
            &k.at(&unit),
            &v.at(&unit),
            &o.at(&unit),
            &d_o.at(&unit),
            &lse.at(&unit),
            &bias.at(&unit),
            steps,
            Sum::cast_from(scale),
        );
    }
}

#[cube]
fn run_unit_key_gradient<Sum: Float, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    d_v: &Tile,
    partitioning: &Partitioning,
    #[comptime] microkernel: UnitKeyGradientMicrokernel,
    #[comptime] visibility: AttentionVisibility,
) {
    let q = operands.input0_tile(partitioning);
    let k = operands.input1_tile(partitioning);
    let v = operands.input2_tile(partitioning);
    let d_o = operands.input3_tile(partitioning);
    let lse = operands.input4_tile(partitioning);
    let delta = operands.input5_tile(partitioning);
    let d_k = served.tile();
    let queries = operands.u32_scalar(0usize);
    let keys = operands.u32_scalar(1usize);
    let scale = operands.f32_scalar(0usize);

    let visible = VisibleKeys::of_keys(keys, queries, visibility);
    let bias = visible.keys_first_bias::<Sum>(partitioning);
    for unit in partitioning {
        let steps = visible.query_steps(&unit, microkernel.seq_kv(), microkernel.seq_q());
        microkernel.runtime().key_gradient::<Sum>(
            &unit,
            &d_k.at(&unit),
            &d_v.at(&unit),
            &q.at(&unit),
            &k.at(&unit),
            &v.at(&unit),
            &d_o.at(&unit),
            &lse.at(&unit),
            &delta.at(&unit),
            &bias.at(&unit),
            steps,
            Sum::cast_from(scale),
        );
    }
}

/// Runs a plane-scope attention backward node (`query_gradient`, `key_gradient`, `delta`, or
/// gradient casts).
#[cube]
pub fn run_plane_attention_backward<EA: Numeric, EL: Numeric, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    aux0: &ComptimeOption<Tile>,
    partitioning: &Partitioning,
    #[comptime] node: AttentionBackwardMicrokernel,
) {
    let define!(Sum) = elem_of::<EA>();
    match comptime!(node) {
        AttentionBackwardMicrokernel::PlaneFragmentQueryGradient {
            microkernel,
            pipelining,
            plane_count,
            visibility,
        } => {
            let define!(Stage) = elem_of::<EL>();
            run_plane_query_gradient::<Sum, Stage, D>(
                operands,
                served,
                aux0.as_ref().unwrap(),
                partitioning,
                microkernel,
                pipelining,
                plane_count,
                visibility,
            );
        }
        AttentionBackwardMicrokernel::PlaneFragmentKeyGradient {
            microkernel,
            pipelining,
            plane_count,
            visibility,
        } => {
            let define!(Stage) = elem_of::<EL>();
            run_plane_key_gradient::<Sum, Stage, D>(
                operands,
                served,
                aux0.as_ref().unwrap(),
                partitioning,
                microkernel,
                pipelining,
                plane_count,
                visibility,
            );
        }
        AttentionBackwardMicrokernel::PlaneDelta => {
            run_plane_delta::<Sum, D>(operands, served, partitioning);
        }
        AttentionBackwardMicrokernel::PlaneCastKeyGradient => {
            let key_sum = operands.input0_tile(partitioning);
            let value_sum = operands.input1_tile(partitioning);
            let d_k = served.tile();
            let d_v = aux0.as_ref().unwrap();
            for plane in partitioning {
                if plane.origin(G) == 0 {
                    let mut d_k_p = d_k.at(&plane);
                    d_k_p.copy_cast_from(&key_sum.at(&plane));
                    let mut d_v_p = d_v.at(&plane);
                    d_v_p.copy_cast_from(&value_sum.at(&plane));
                }
            }
        }
        AttentionBackwardMicrokernel::PlaneCastQueryGradient => {
            let sum = operands.input0_tile(partitioning);
            let d_q = served.tile();
            for plane in partitioning {
                let mut d_q_p = d_q.at(&plane);
                d_q_p.copy_cast_from(&sum.at(&plane));
            }
        }
        _ => {}
    }
}

#[cube]
#[allow(
    clippy::too_many_arguments,
    reason = "forwards plane query-gradient operands, pipelining, plane count, and visibility"
)]
fn run_plane_query_gradient<Sum: Float, Stage: Float, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    delta: &Tile,
    partitioning: &Partitioning,
    #[comptime] microkernel: PlaneQueryGradientMicrokernel,
    #[comptime] pipelining: Pipelining,
    #[comptime] planes: usize,
    #[comptime] visibility: AttentionVisibility,
) {
    let q = operands.input0_tile(partitioning);
    let k = operands.input1_tile(partitioning);
    let v = operands.input2_tile(partitioning);
    let o = operands.input3_tile(partitioning);
    let d_o = operands.input4_tile(partitioning);
    let lse = operands.input5_tile(partitioning);
    let d_q = served.tile();
    let queries = operands.u32_scalar(0usize);
    let keys = operands.u32_scalar(1usize);
    let scale = operands.f32_scalar(0usize);

    let visible = VisibleKeys::of_keys(keys, queries, visibility);
    let bias = visible.bias::<Sum>(partitioning);
    for plane in partitioning {
        let steps = visible.key_steps(&plane, microkernel.seq_q(), microkernel.seq_kv());
        microkernel.runtime().query_gradient::<Sum, Stage>(
            &plane,
            &d_q.at(&plane),
            &delta.at(&plane),
            &q.at(&plane),
            &k.at(&plane),
            &v.at(&plane),
            &o.at(&plane),
            &d_o.at(&plane),
            &lse.at(&plane),
            &bias.at(&plane),
            steps,
            Sum::cast_from(scale),
            pipelining,
            planes,
        );
    }
}

#[cube]
#[allow(
    clippy::too_many_arguments,
    reason = "forwards plane key-gradient operands, pipelining, plane count, and visibility"
)]
fn run_plane_key_gradient<Sum: Float, Stage: Float, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    d_v: &Tile,
    partitioning: &Partitioning,
    #[comptime] microkernel: PlaneKeyGradientMicrokernel,
    #[comptime] pipelining: Pipelining,
    #[comptime] planes: usize,
    #[comptime] visibility: AttentionVisibility,
) {
    let q = operands.input0_tile(partitioning);
    let k = operands.input1_tile(partitioning);
    let v = operands.input2_tile(partitioning);
    let d_o = operands.input3_tile(partitioning);
    let lse = operands.input4_tile(partitioning);
    let delta = operands.input5_tile(partitioning);
    let d_k = served.tile();
    let queries = operands.u32_scalar(0usize);
    let keys = operands.u32_scalar(1usize);
    let scale = operands.f32_scalar(0usize);

    let visible = VisibleKeys::of_keys(keys, queries, visibility);
    let bias = visible.keys_first_bias::<Sum>(partitioning);
    for plane in partitioning {
        let steps = visible.query_steps(&plane, microkernel.seq_kv(), microkernel.seq_q());
        microkernel.runtime().key_gradient::<Sum, Stage>(
            &plane,
            &d_k.at(&plane),
            &d_v.at(&plane),
            &q.at(&plane),
            &k.at(&plane),
            &v.at(&plane),
            &d_o.at(&plane),
            &lse.at(&plane),
            &delta.at(&plane),
            &bias.at(&plane),
            steps,
            Sum::cast_from(scale),
            pipelining,
            planes,
        );
    }
}

#[cube]
fn run_plane_delta<Sum: Float, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    partitioning: &Partitioning,
) {
    let o = operands.input0_tile(partitioning);
    let d_o = operands.input1_tile(partitioning);
    let delta = served.tile();
    for plane in partitioning {
        PlaneDeltaMicrokernel::delta::<Sum>(
            &plane,
            &delta.at(&plane),
            &d_o.at(&plane),
            &o.at(&plane),
        );
    }
}

/// Runs a cube-scope attention backward node.
#[cube]
pub fn run_cube_attention_backward<EA: Numeric, EL: Numeric, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    aux0: &ComptimeOption<Tile>,
    raw_outputs: &mut ComptimeOption<RawOutputs>,
    partitioning: &Partitioning,
    #[comptime] node: AttentionBackwardMicrokernel,
) {
    let define!(Stage) = elem_of::<EL>();
    match comptime!(node) {
        AttentionBackwardMicrokernel::CubeStagedQueryGradient {
            microkernel,
            pipelining,
            visibility,
        } => {
            let define!(Sum) = elem_of::<EA>();
            run_cube_query_gradient::<Sum, Stage, D>(
                operands,
                served,
                aux0.as_ref().unwrap(),
                partitioning,
                microkernel,
                pipelining,
                visibility,
            );
        }
        AttentionBackwardMicrokernel::CubeStagedKeyGradient {
            microkernel,
            pipelining,
            visibility,
            atomic_sum,
        } => {
            let d_k = served.tile();
            if comptime!(atomic_sum) {
                let d_v = raw_outputs
                    .as_mut()
                    .unwrap()
                    .atomic0
                    .as_mut()
                    .unwrap()
                    .tile_mut(partitioning);
                run_cube_key_gradient::<f32, Stage>(
                    operands,
                    &d_k,
                    &d_v,
                    partitioning,
                    microkernel,
                    pipelining,
                    visibility,
                );
            } else {
                let define!(Sum) = elem_of::<EA>();
                run_cube_key_gradient::<Sum, Stage>(
                    operands,
                    &d_k,
                    aux0.as_ref().unwrap(),
                    partitioning,
                    microkernel,
                    pipelining,
                    visibility,
                );
            }
        }
        _ => {}
    }
}

#[cube]
#[allow(
    clippy::too_many_arguments,
    reason = "forwards cube staged query-gradient operands, pipelining, and visibility"
)]
fn run_cube_query_gradient<Sum: Float, Stage: Float, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    delta: &Tile,
    partitioning: &Partitioning,
    #[comptime] microkernel: CubeQueryGradientMicrokernel,
    #[comptime] pipelining: Pipelining,
    #[comptime] visibility: AttentionVisibility,
) {
    let q = operands.input0_tile(partitioning);
    let k = operands.input1_tile(partitioning);
    let v = operands.input2_tile(partitioning);
    let o = operands.input3_tile(partitioning);
    let d_o = operands.input4_tile(partitioning);
    let lse = operands.input5_tile(partitioning);
    let d_q = served.tile();
    let queries = operands.u32_scalar(0usize);
    let keys = operands.u32_scalar(1usize);
    let scale = operands.f32_scalar(0usize);

    let visible = VisibleKeys::of_keys(keys, queries, visibility);
    let bias = visible.bias::<Sum>(partitioning);
    for cube in partitioning {
        let steps = visible.key_steps(&cube, microkernel.seq_q(), microkernel.seq_kv());
        microkernel.runtime().query_gradient::<Sum, Stage>(
            &cube,
            &d_q.at(&cube),
            &delta.at(&cube),
            &q.at(&cube),
            &k.at(&cube),
            &v.at(&cube),
            &o.at(&cube),
            &d_o.at(&cube),
            &lse.at(&cube),
            &bias.at(&cube),
            steps,
            Sum::cast_from(scale),
            pipelining,
        );
    }
}

#[cube]
#[allow(
    clippy::too_many_arguments,
    reason = "forwards cube staged key-gradient operands, pipelining, and visibility"
)]
fn run_cube_key_gradient<Sum: Float, Stage: Float>(
    operands: &KernelOperands,
    d_k: &Tile,
    d_v: &Tile,
    partitioning: &Partitioning,
    #[comptime] microkernel: CubeKeyGradientMicrokernel,
    #[comptime] pipelining: Pipelining,
    #[comptime] visibility: AttentionVisibility,
) {
    let q = operands.input0_tile(partitioning);
    let k = operands.input1_tile(partitioning);
    let v = operands.input2_tile(partitioning);
    let d_o = operands.input3_tile(partitioning);
    let lse = operands.input4_tile(partitioning);
    let delta = operands.input5_tile(partitioning);
    let queries = operands.u32_scalar(0usize);
    let keys = operands.u32_scalar(1usize);
    let scale = operands.f32_scalar(0usize);

    let visible = VisibleKeys::of_keys(keys, queries, visibility);
    let bias = visible.keys_first_bias::<Sum>(partitioning);
    for cube in partitioning {
        let steps = visible.query_steps(&cube, microkernel.seq_kv(), microkernel.seq_q());
        microkernel.runtime().key_gradient::<Sum, Stage>(
            &cube,
            &d_k.at(&cube),
            &d_v.at(&cube),
            &q.at(&cube),
            &k.at(&cube),
            &v.at(&cube),
            &d_o.at(&cube),
            &lse.at(&cube),
            &delta.at(&cube),
            &bias.at(&cube),
            steps,
            Sum::cast_from(scale),
            pipelining,
        );
    }
}

/// Runs a hypercube-scope key-gradient attention backward node.
#[cube]
#[allow(
    clippy::too_many_arguments,
    reason = "forwards hypercube attention backward operands, pipelining, visibility, and atomic flag"
)]
pub fn run_hypercube_attention_backward<EA: Numeric, EL: Numeric, D: ServedDestination>(
    operands: &KernelOperands,
    served: &D,
    aux0: &ComptimeOption<Tile>,
    raw_outputs: &mut ComptimeOption<RawOutputs>,
    partitioning: &Partitioning,
    #[comptime] microkernel: HypercubeKeyGradientMicrokernel,
    #[comptime] pipelining: Pipelining,
    #[comptime] visibility: AttentionVisibility,
    #[comptime] atomic_kv: bool,
) {
    let define!(Stage) = elem_of::<EL>();
    let d_k = served.tile();
    let raw = raw_outputs.as_mut().unwrap();
    if comptime!(atomic_kv) {
        let d_v = raw.atomic0.as_mut().unwrap().tile_mut(partitioning);
        let d_q = raw.atomic1.as_mut().unwrap().tile_mut(partitioning);
        run_hypercube_key_gradient::<f32, Stage>(
            operands,
            &d_k,
            &d_v,
            &d_q,
            partitioning,
            microkernel,
            pipelining,
            visibility,
        );
    } else {
        let define!(Sum) = elem_of::<EA>();
        let d_q = raw.atomic0.as_mut().unwrap().tile_mut(partitioning);
        run_hypercube_key_gradient::<Sum, Stage>(
            operands,
            &d_k,
            aux0.as_ref().unwrap(),
            &d_q,
            partitioning,
            microkernel,
            pipelining,
            visibility,
        );
    }
}

#[cube]
#[allow(
    clippy::too_many_arguments,
    reason = "forwards hypercube key-gradient tiles, pipelining, and visibility"
)]
fn run_hypercube_key_gradient<Sum: Float, Stage: Float>(
    operands: &KernelOperands,
    d_k: &Tile,
    d_v: &Tile,
    d_q: &Tile,
    partitioning: &Partitioning,
    #[comptime] microkernel: HypercubeKeyGradientMicrokernel,
    #[comptime] pipelining: Pipelining,
    #[comptime] visibility: AttentionVisibility,
) {
    let q = operands.input0_tile(partitioning);
    let k = operands.input1_tile(partitioning);
    let v = operands.input2_tile(partitioning);
    let d_o = operands.input3_tile(partitioning);
    let lse = operands.input4_tile(partitioning);
    let delta = operands.input5_tile(partitioning);
    let queries = operands.u32_scalar(0usize);
    let keys = operands.u32_scalar(1usize);
    let scale = operands.f32_scalar(0usize);

    let visible = VisibleKeys::of_keys(keys, queries, visibility);
    let bias = visible.keys_first_bias::<Sum>(partitioning);
    for cube in partitioning {
        let steps = visible.query_steps(&cube, microkernel.seq_kv(), microkernel.seq_q());
        microkernel.runtime().key_gradient::<Sum, Stage>(
            &cube,
            &d_k.at(&cube),
            &d_v.at(&cube),
            &d_q.at(&cube),
            &q.at(&cube),
            &k.at(&cube),
            &v.at(&cube),
            &d_o.at(&cube),
            &lse.at(&cube),
            &delta.at(&cube),
            &bias.at(&cube),
            steps,
            Sum::cast_from(scale),
            pipelining,
        );
    }
}
