//! Single-launch `KV`-streaming FlashAttention microkernel built on `cubecl-tile`'s
//! `Stages<OperandPair>` pipelined walk, warp-cooperative online softmax (`plane_max` /
//! `plane_sum`), and register-resident output accumulation.

use cubecl::tile::stage::Pipelining;
use cubecl::tile::{Dimension, Region, StageStorage, Stages, Tile};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_std::expr::{ExprNode, ExprTree};

use crate::indexing::extract_lane;
use crate::map::eval_expr_f32;

/// Compile-time configuration and facade for the cube-scoped `KV`-streaming FlashAttention
/// microkernel.
///
/// Streams `(K, V)` blocks along `kv_dim` through `Stages::smem` while holding `Q` in shared
/// memory and `(m, l, O)` strictly in registers, materializing zero `[Q, KV]` global buffers.
#[derive(CubeType, Debug, Clone, PartialEq, Eq, Hash)]
pub struct CubeFlashAttentionMicrokernel {
    #[cube(comptime)]
    pub q_dim: Dimension,
    #[cube(comptime)]
    pub kv_dim: Dimension,
    #[cube(comptime)]
    pub d_dim: Dimension,
    #[cube(comptime)]
    pub dv_dim: Dimension,
    #[cube(comptime)]
    pub q_total: usize,
    #[cube(comptime)]
    pub kv_total: usize,
    #[cube(comptime)]
    pub bq_plane: usize,
    #[cube(comptime)]
    pub bkv: usize,
    #[cube(comptime)]
    pub plane_count: usize,
    #[cube(comptime)]
    pub plane_size: usize,
    #[cube(comptime)]
    pub pipelining: Pipelining,
    #[cube(comptime)]
    pub score_expr: Option<ExprTree>,
    #[cube(comptime)]
    pub emit_lse: bool,
}

impl CubeFlashAttentionMicrokernel {
    /// Construct a [`CubeFlashAttentionMicrokernel`] facade.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        q_dim: Dimension,
        kv_dim: Dimension,
        d_dim: Dimension,
        dv_dim: Dimension,
        q_total: usize,
        kv_total: usize,
        bq_plane: usize,
        bkv: usize,
        plane_count: usize,
        plane_size: usize,
        pipelining: Pipelining,
        score_expr: Option<ExprTree>,
        emit_lse: bool,
    ) -> Self {
        Self {
            q_dim,
            kv_dim,
            d_dim,
            dv_dim,
            q_total,
            kv_total,
            bq_plane,
            bkv,
            plane_count,
            plane_size,
            pipelining,
            score_expr,
            emit_lse,
        }
    }
}

#[allow(
    clippy::needless_range_loop,
    reason = "cube #[unroll] loops require integer range iteration"
)]
#[cube]
fn collect_score_coords(
    cube: &Region,
    global_q: usize,
    global_kv: usize,
    #[comptime] q_dim: Dimension,
    #[comptime] kv_dim: Dimension,
    #[comptime] expr: ExprTree,
) -> Sequence<f32> {
    let mut coords = Sequence::<f32>::new();
    let count = comptime!(expr.nodes.len());
    #[unroll]
    for idx in 0..count {
        let node = comptime!(expr.nodes[idx].clone());
        if let ExprNode::Coord(dim) = comptime!(node) {
            let val = if comptime!(dim == q_dim) {
                f32::cast_from(global_q)
            } else if comptime!(dim == kv_dim) {
                f32::cast_from(global_kv)
            } else {
                f32::cast_from(cube.origin(dim))
            };
            coords.push(val);
        }
    }
    coords
}

#[cube]
fn apply_score_expr(
    raw_score: f32,
    cube: &Region,
    global_q: usize,
    global_kv: usize,
    scalars: &Sequence<f32>,
    #[comptime] q_dim: Dimension,
    #[comptime] kv_dim: Dimension,
    #[comptime] score_expr: Option<ExprTree>,
) -> f32 {
    if comptime!(score_expr.is_some()) {
        let expr = comptime!(score_expr.unwrap());
        let mut inputs = Sequence::<f32>::new();
        inputs.push(raw_score);
        let restricted = Sequence::<f32>::new();
        let coords = collect_score_coords(
            cube,
            global_q,
            global_kv,
            q_dim,
            kv_dim,
            comptime!(expr.clone()),
        );
        eval_expr_f32(expr, &inputs, &restricted, &coords, scalars)
    } else {
        raw_score
    }
}

#[cube]
fn stage_query_to_smem(
    q: &Tile,
    q_smem: &mut Shared<[f32]>,
    #[comptime] b_q: usize,
    #[comptime] d_extent: usize,
) {
    let define!(QE) = q.element();
    let size!(QW) = q.vector_size();
    let q_view = q.flat::<QE, QW>();
    let total_cells = comptime!(b_q * d_extent);
    let q_w = QW::value();
    let total_lines = comptime!(total_cells.div_ceil(q_w));
    let mut line = UNIT_POS as usize;
    let stride = CUBE_DIM as usize;
    while line < total_lines {
        let vec = q_view.read(line);
        #[unroll]
        for u in 0..QW::value() {
            let idx = line * QW::value() + u;
            if idx < total_cells {
                q_smem[idx] = f32::cast_from(vec.extract(u));
            }
        }
        line += stride;
    }
}

#[cube]
fn dot_q_k_row(
    q_smem: &Shared<[f32]>,
    q_row_offset: usize,
    k_stage: &Tile,
    k_local: usize,
    #[comptime] d_extent: usize,
) -> f32 {
    let define!(KE) = k_stage.element();
    let size!(KW) = k_stage.vector_size();
    let k_view = k_stage.flat::<KE, KW>();
    let k_w = KW::value();
    let mut dot = 0.0f32;
    if comptime!(d_extent.is_multiple_of(k_w)) {
        let d_lines = comptime!(d_extent / k_w);
        let k_line_base = k_local * d_lines;
        for dl in 0..d_lines {
            let k_vec = k_view.read(k_line_base + dl);
            let q_base = q_row_offset + dl * k_w;
            #[unroll]
            for u in 0..KW::value() {
                dot += q_smem[q_base + u] * f32::cast_from(k_vec.extract(u));
            }
        }
    } else {
        let k_elem_base = k_local * d_extent;
        for d in 0..d_extent {
            let k_idx = k_elem_base + d;
            let kv = f32::cast_from(extract_lane::<KE, KW>(
                k_view.read(k_idx / k_w),
                k_idx % k_w,
            ));
            dot += q_smem[q_row_offset + d] * kv;
        }
    }
    dot
}

#[cube]
fn read_v_elem(
    v_stage: &Tile,
    k_local: usize,
    dv_col: usize,
    #[comptime] dv_extent: usize,
) -> f32 {
    let define!(VE) = v_stage.element();
    let size!(VW) = v_stage.vector_size();
    let v_view = v_stage.flat::<VE, VW>();
    let v_idx = k_local * dv_extent + dv_col;
    f32::cast_from(extract_lane::<VE, VW>(
        v_view.read(v_idx / VW::value()),
        v_idx % VW::value(),
    ))
}

#[cube]
fn write_out_row<OutE: Numeric, OutW: Size>(
    out: &mut Tile,
    local_q: usize,
    acc: &Array<f32>,
    r_acc_base: usize,
    inv_l: f32,
    lane: usize,
    #[comptime] dv_extent: usize,
    #[comptime] dv_per_lane: usize,
    #[comptime] plane_size: usize,
) {
    let mut out_view = out.flat_mut::<OutE, OutW>();
    let out_w = OutW::value();
    if comptime!(out_w == 1) {
        let row_base = local_q * dv_extent;
        #[unroll]
        for j in 0..dv_per_lane {
            let dv_col = j * plane_size + lane;
            if dv_col < dv_extent {
                let val = OutE::cast_from(acc[r_acc_base + j] * inv_l);
                out_view.write(row_base + dv_col, Vector::new(val));
            }
        }
    } else {
        // When OutW > 1, lanes pack contiguous OutW-wide vectors along DV via plane_size stride
        // over dv_lines = dv_extent / OutW. Note: dv_per_lane is sized by dv_lines * OutW when
        // OutW > 1; callers bind out with width 1 for streamed attention so the branch above runs.
        let dv_lines = comptime!(dv_extent / out_w);
        let row_line_base = local_q * dv_lines;
        let lines_per_lane = comptime!(dv_lines.div_ceil(plane_size));
        #[unroll]
        for jl in 0..lines_per_lane {
            let dv_line = jl * plane_size + lane;
            if dv_line < dv_lines {
                let mut vec = Vector::<OutE, OutW>::empty();
                #[unroll]
                for u in 0..OutW::value() {
                    let val = OutE::cast_from(acc[r_acc_base + jl * out_w + u] * inv_l);
                    vec.insert(u, val);
                }
                out_view.write(row_line_base + dv_line, vec);
            }
        }
    }
}

#[cube]
fn write_lse_scalar(lse_out: &mut Tile, local_q: usize, val: f32) {
    let define!(LE) = lse_out.element();
    let size!(LW) = lse_out.vector_size();
    let mut lse_view = lse_out.flat_mut::<LE, LW>();
    lse_view.write(local_q, Vector::new(LE::cast_from(val)));
}

#[allow(
    clippy::too_many_arguments,
    reason = "FlashAttention microkernel binds Q, K, V, scalars, output, and optional LSE"
)]
#[cube]
pub fn cube_flash_attention_microkernel(
    cube: &Region,
    q: &Tile,
    k: &Tile,
    v: &Tile,
    scalars: &Sequence<f32>,
    out: &mut Tile,
    lse_out: &mut Tile,
    #[comptime] config: CubeFlashAttentionMicrokernel,
) {
    let q_dim = comptime!(config.q_dim);
    let kv_dim = comptime!(config.kv_dim);
    let d_dim = comptime!(config.d_dim);
    let dv_dim = comptime!(config.dv_dim);
    let q_total = comptime!(config.q_total);
    let kv_total = comptime!(config.kv_total);
    let bq_plane = comptime!(config.bq_plane);
    let bkv = comptime!(config.bkv);
    let plane_count = comptime!(config.plane_count);
    let plane_size = comptime!(config.plane_size);
    let pipelining = comptime!(config.pipelining);
    let score_expr = comptime!(config.score_expr.clone());
    let emit_lse = comptime!(config.emit_lse);

    let b_q = comptime!(bq_plane * plane_count);
    let d_extent = comptime!(q.space().extent(d_dim));
    let dv_extent = comptime!(out.space().extent(dv_dim));
    let size!(OutW) = out.vector_size();
    let out_w = OutW::value();
    let dv_per_lane = comptime!(if out_w == 1 {
        dv_extent.div_ceil(plane_size)
    } else {
        (dv_extent / out_w).div_ceil(plane_size) * out_w
    });
    let k_passes = comptime!(bkv.div_ceil(plane_size));
    let neg_inf = f32::new(f64::NEG_INFINITY);

    // Stage Q once in f32 shared memory so every KV step reads Q at full smem broadcast speed.
    let mut q_smem = Shared::<[f32]>::new_slice(comptime!(b_q * d_extent));
    stage_query_to_smem(q, &mut q_smem, b_q, d_extent);

    // Tiny per-plane softmax probability scratch (`plane_count * bkv * 4B`).
    let mut p_smem = Shared::<[f32]>::new_slice(comptime!(plane_count * bkv));

    // Register-resident online softmax state `(m, l, O)` per plane/lane.
    let mut m = Array::<f32>::new(bq_plane);
    let mut l = Array::<f32>::new(bq_plane);
    let mut acc = Array::<f32>::new(comptime!(bq_plane * dv_per_lane));

    #[unroll]
    for r in 0..bq_plane {
        m[r] = neg_inf;
        l[r] = 0.0f32;
        let r_base = r * dv_per_lane;
        #[unroll]
        for j in 0..dv_per_lane {
            acc[r_base + j] = 0.0f32;
        }
    }

    sync_cube();

    let walk = cube.walk();
    let mut stages = Stages::smem(&walk, k, v, StageStorage::STRIDED, pipelining, None);
    let q_origin = cube.origin(q_dim);
    let plane_id = (UNIT_POS / PLANE_DIM) as usize;
    let lane = UNIT_POS_PLANE as usize;
    let p_base = plane_id * bkv;

    stages.walk(walk, |slot, stage| {
        slot.consume(|k_stage, v_stage| {
            let kv_origin = stage.origin(kv_dim);
            for r in 0..bq_plane {
                let local_q = plane_id * bq_plane + r;
                let global_q = q_origin + local_q;
                let q_row_offset = local_q * d_extent;

                let mut s_vals = Array::<f32>::new(k_passes);
                let mut row_max = neg_inf;
                #[unroll]
                for kp in 0..k_passes {
                    let k_local = kp * plane_size + lane;
                    let global_kv = kv_origin + k_local;
                    let in_bounds =
                        k_local < bkv && global_kv < kv_total && global_q < q_total;
                    let s = if in_bounds {
                        let raw = dot_q_k_row(&q_smem, q_row_offset, k_stage, k_local, d_extent);
                        apply_score_expr(
                            raw,
                            cube,
                            global_q,
                            global_kv,
                            scalars,
                            q_dim,
                            kv_dim,
                            comptime!(score_expr.clone()),
                        )
                    } else {
                        neg_inf
                    };
                    s_vals[kp] = s;
                    row_max = row_max.max(s);
                }

                let m_tile = plane_max(row_max);
                let has_visible = m_tile > neg_inf;
                let m_prev = m[r];
                let m_new = select(has_visible, m_prev.max(m_tile), m_prev);
                let l_prev = l[r];
                let alpha = select(
                    has_visible && l_prev > 0.0f32,
                    (m_prev - m_new).exp(),
                    select(has_visible, 0.0f32, 1.0f32),
                );

                let mut p_sum_local = 0.0f32;
                #[unroll]
                for kp in 0..k_passes {
                    let k_local = kp * plane_size + lane;
                    let s = s_vals[kp];
                    let p = select(has_visible && s > neg_inf, (s - m_new).exp(), 0.0f32);
                    if k_local < bkv {
                        p_sum_local += p;
                        p_smem[p_base + k_local] = p;
                    }
                }
                let l_tile = plane_sum(p_sum_local);
                if has_visible {
                    l[r] = l_prev * alpha + l_tile;
                    m[r] = m_new;
                }
                // Uniform across all planes (WGSL lowers `sync_plane` to `workgroupBarrier`).
                sync_plane();

                if has_visible {
                    let r_acc_base = r * dv_per_lane;
                    #[unroll]
                    for j in 0..dv_per_lane {
                        acc[r_acc_base + j] *= alpha;
                    }

                    let v_valid = (kv_total - kv_origin).min(bkv);
                    for k_local in 0..v_valid {
                        let p_k = p_smem[p_base + k_local];
                        if comptime!(out_w == 1) {
                            #[unroll]
                            for j in 0..dv_per_lane {
                                let dv_col = j * plane_size + lane;
                                if dv_col < dv_extent {
                                    let v_val = read_v_elem(v_stage, k_local, dv_col, dv_extent);
                                    acc[r_acc_base + j] += p_k * v_val;
                                }
                            }
                        } else {
                            let dv_lines = comptime!(dv_extent / out_w);
                            let lines_per_lane = comptime!(dv_lines.div_ceil(plane_size));
                            #[unroll]
                            for jl in 0..lines_per_lane {
                                let dv_line = jl * plane_size + lane;
                                if dv_line < dv_lines {
                                    #[unroll]
                                    for u in 0..OutW::value() {
                                        let dv_col = dv_line * out_w + u;
                                        let v_val =
                                            read_v_elem(v_stage, k_local, dv_col, dv_extent);
                                        acc[r_acc_base + jl * out_w + u] += p_k * v_val;
                                    }
                                }
                            }
                        }
                    }
                }
                // Uniform across all planes before the next `r` reuses `p_smem`.
                sync_plane();
            }
        });
    });

    stages.free();

    let define!(OutE) = out.element();
    for r in 0..bq_plane {
        let local_q = plane_id * bq_plane + r;
        let global_q = q_origin + local_q;
        if global_q < q_total {
            let l_val = l[r];
            let inv_l = select(l_val > 0.0f32, l_val.recip(), 0.0f32);
            write_out_row::<OutE, OutW>(
                out,
                local_q,
                &acc,
                r * dv_per_lane,
                inv_l,
                lane,
                dv_extent,
                dv_per_lane,
                plane_size,
            );
            if comptime!(emit_lse) && lane == 0 {
                let lse_val = select(l_val > 0.0f32, m[r] + l_val.ln(), neg_inf);
                write_lse_scalar(lse_out, local_q, lse_val);
            }
        }
    }
}

#[cube]
impl CubeFlashAttentionMicrokernel {
    /// Construct a device-side facade handle from comptime configuration `config`.
    pub fn from_comptime(#[comptime] config: CubeFlashAttentionMicrokernel) -> Self {
        CubeFlashAttentionMicrokernel {
            q_dim: comptime!(config.q_dim),
            kv_dim: comptime!(config.kv_dim),
            d_dim: comptime!(config.d_dim),
            dv_dim: comptime!(config.dv_dim),
            q_total: comptime!(config.q_total),
            kv_total: comptime!(config.kv_total),
            bq_plane: comptime!(config.bq_plane),
            bkv: comptime!(config.bkv),
            plane_count: comptime!(config.plane_count),
            plane_size: comptime!(config.plane_size),
            pipelining: comptime!(config.pipelining),
            score_expr: comptime!(config.score_expr.clone()),
            emit_lse: comptime!(config.emit_lse),
        }
    }

    /// Invoke the cube-scoped `KV`-streaming FlashAttention microkernel via its Facade Struct.
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attention(
        &self,
        cube: &Region,
        q: &Tile,
        k: &Tile,
        v: &Tile,
        scalars: &Sequence<f32>,
        out: &mut Tile,
        lse_out: &mut Tile,
    ) {
        let cfg = comptime!(CubeFlashAttentionMicrokernel {
            q_dim: self.q_dim,
            kv_dim: self.kv_dim,
            d_dim: self.d_dim,
            dv_dim: self.dv_dim,
            q_total: self.q_total,
            kv_total: self.kv_total,
            bq_plane: self.bq_plane,
            bkv: self.bkv,
            plane_count: self.plane_count,
            plane_size: self.plane_size,
            pipelining: self.pipelining,
            score_expr: self.score_expr.clone(),
            emit_lse: self.emit_lse,
        });
        cube_flash_attention_microkernel(cube, q, k, v, scalars, out, lse_out, cfg);
    }
}
