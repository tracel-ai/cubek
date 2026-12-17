//! Single-launch `KV`-streaming FlashAttention microkernel built on `cubecl-tile`.
//!
//! Dispatches at compile time across three specialized paths:
//! - [`FlashAttentionMode::Mma`]: hardware Tensor Core MMA (`Q @ K^T` and `P @ V`) via
//!   `Tile::accumulator` and `Tile::rescaled_accumulator` over pipelined `Stages::smem`.
//! - [`FlashAttentionMode::DecodeKvSplit`]: multi-plane `KV`-split register-resident decode
//!   (`Q` held in registers across lanes, warp-cooperative dot product, shared-memory partial merge).
//! - [`FlashAttentionMode::Simt`]: general pipelined `Stages::smem` online-softmax attention with
//!   causal step skipping, fast `exp2` scaling, and `bq_plane`-row `K`/`V` reuse.

use cubecl::tile::ops::softmax::OnlineSoftmax;
use cubecl::tile::procedural::{Procedural, Reads, Recipe, RecipeCoords, RecipeExpand};
use cubecl::tile::stage::{FragmentLoads, Pipelining, RowChunks};
use cubecl::tile::{
    Dimension, Levels, Region, Scratch, Semiring, Space, StageOrder, StageStorage, Stages, Tile,
};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_std::expr::{ExprNode, ExprTree};

use crate::indexing::extract_lane;
use crate::map::eval_expr_f32;

/// `log2(e)` used to lower `exp(x)` into hardware-accelerated `exp2(x * LOG2_E)`.
const LOG2_E: f32 = core::f32::consts::LOG2_E;

/// Fast-path score transform recognized by the planner from the pure-math score [`ExprTree`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum AttentionFastScore {
    /// Evaluate the arbitrary [`ExprTree`] stored in [`CubeFlashAttentionMicrokernel::score_expr`].
    #[default]
    General,
    /// Multiply raw dot product by `f32::from_bits(scale_bits)` and optionally apply a causal
    /// upper-triangular mask `kv <= q + offset` (plus in-bounds `kv < kv_total && q < q_total`).
    Scaled {
        scale_bits: u32,
        causal_offset: Option<i32>,
    },
}

/// Compile-time execution strategy for [`CubeFlashAttentionMicrokernel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum FlashAttentionMode {
    /// Pipelined `Stages::smem` SIMT attention with `bq_plane`-row `K`/`V` reuse.
    #[default]
    Simt,
    /// Multi-plane `KV`-split register-resident decode (`planes_kv` planes cooperate per query row).
    DecodeKvSplit { planes_kv: usize },
    /// Hardware Tensor Core MMA (`Q @ K^T` and `P @ V`) over pipelined `Stages::smem` with
    /// scores materialized in compact per-plane shared-memory windows.
    Mma {
        mma_m: usize,
        mma_n: usize,
        mma_k: usize,
        use_manual_mma: bool,
    },
    /// In-register hardware manual-MMA FlashAttention (`Tile::stage_accumulator` +
    /// `OnlineSoftmax::along` + `logits.cast`) with zero score/probability shared memory and zero
    /// intra-step plane barriers.
    MmaFragments {
        mma_m: usize,
        mma_n: usize,
        mma_k: usize,
    },
}

/// Compile-time configuration and facade for the cube-scoped `KV`-streaming FlashAttention
/// microkernel.
///
/// Materializes zero `[Q, KV]` global buffers, holding online softmax state `(m, l, O)` strictly
/// in registers (with compact per-plane scratch for `Mma` score windows or `DecodeKvSplit` merge).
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
    #[cube(comptime)]
    pub fast_score: AttentionFastScore,
    #[cube(comptime)]
    pub mode: FlashAttentionMode,
}

impl CubeFlashAttentionMicrokernel {
    /// Construct a [`CubeFlashAttentionMicrokernel`] facade defaulting to [`FlashAttentionMode::Simt`]
    /// and [`AttentionFastScore::General`].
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
            fast_score: AttentionFastScore::General,
            mode: FlashAttentionMode::Simt,
        }
    }

    /// Attach a planner-recognized [`AttentionFastScore`] transform.
    pub fn with_fast_score(mut self, fast_score: AttentionFastScore) -> Self {
        self.fast_score = fast_score;
        self
    }

    /// Select the compile-time [`FlashAttentionMode`].
    pub fn with_mode(mut self, mode: FlashAttentionMode) -> Self {
        self.mode = mode;
        self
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

/// Exclusive upper bound on visible `KV` indices for query index `q_idx` under `causal_offset`.
#[cube]
fn causal_kv_limit(q_idx: usize, kv_total: usize, #[comptime] causal_offset: Option<i32>) -> usize {
    match comptime!(causal_offset) {
        None => kv_total,
        Some(offset) => {
            if comptime!(offset >= 0) {
                (q_idx + comptime!(offset as usize) + 1usize).min(kv_total)
            } else {
                let neg = comptime!(offset.unsigned_abs() as usize);
                if q_idx + 1usize > neg {
                    (q_idx + 1usize - neg).min(kv_total)
                } else {
                    usize::new(0)
                }
            }
        }
    }
}

/// Compute `exp(x)` via `exp2(x * LOG2_E)`.
#[cube]
fn fast_exp(x: f32) -> f32 {
    (x * LOG2_E).exp2()
}

/// Apply either the fast scaled/causal score or the arbitrary `score_expr`.
#[allow(clippy::too_many_arguments)]
#[cube]
fn eval_score(
    raw: f32,
    cube: &Region,
    global_q: usize,
    global_kv: usize,
    scalars: &Sequence<f32>,
    #[comptime] q_dim: Dimension,
    #[comptime] kv_dim: Dimension,
    #[comptime] fast_score: AttentionFastScore,
    #[comptime] score_expr: Option<ExprTree>,
) -> f32 {
    match comptime!(fast_score) {
        AttentionFastScore::Scaled {
            scale_bits,
            causal_offset,
        } => {
            let scale = comptime!(f32::from_bits(scale_bits));
            match comptime!(causal_offset) {
                None => raw * scale,
                Some(offset) => {
                    let visible = if comptime!(offset >= 0) {
                        global_kv <= global_q + comptime!(offset as usize)
                    } else {
                        let neg = comptime!(offset.unsigned_abs() as usize);
                        global_kv + neg <= global_q
                    };
                    select(visible, raw * scale, f32::new(f64::NEG_INFINITY))
                }
            }
        }
        AttentionFastScore::General => {
            apply_score_expr(raw, cube, global_q, global_kv, scalars, q_dim, kv_dim, score_expr)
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

// ---------------------------------------------------------------------------
// Path 1: Multi-plane KV-split register-resident decode
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
#[cube]
fn run_decode_kv_split(
    cube: &Region,
    q: &Tile,
    k: &Tile,
    v: &Tile,
    scalars: &Sequence<f32>,
    out: &mut Tile,
    lse_out: &mut Tile,
    #[comptime] config: CubeFlashAttentionMicrokernel,
    #[comptime] planes_kv: usize,
) {
    let q_dim = comptime!(config.q_dim);
    let kv_dim = comptime!(config.kv_dim);
    let d_dim = comptime!(config.d_dim);
    let dv_dim = comptime!(config.dv_dim);
    let q_total = comptime!(config.q_total);
    let kv_total = comptime!(config.kv_total);
    let plane_size = comptime!(config.plane_size);
    let fast_score = comptime!(config.fast_score);
    let score_expr = comptime!(config.score_expr.clone());
    let emit_lse = comptime!(config.emit_lse);

    let d_ext = comptime!(q.space().extent(d_dim));
    let dv_ext = comptime!(out.space().extent(dv_dim));
    let define!(QE) = q.element();
    let size!(QW) = q.vector_size();
    let define!(KE) = k.element();
    let size!(KW) = k.vector_size();
    let define!(VE) = v.element();
    let size!(VW) = v.vector_size();
    let define!(OutE) = out.element();
    let size!(OutW) = out.vector_size();

    let kv_plane = (UNIT_POS / PLANE_DIM) as usize;
    let lane = UNIT_POS_PLANE as usize;
    let global_q = cube.origin(q_dim);
    let neg_inf = f32::new(f64::NEG_INFINITY);

    let kw = KW::value();
    let d_lines = comptime!(d_ext / kw);
    let lines_per_lane = comptime!(d_lines.div_ceil(plane_size).max(1));

    // Load Q[0, :] once into registers across lanes, matching K/V's vectorized layout.
    let mut q_reg = Array::<f32>::new(comptime!(lines_per_lane * kw));
    let q_view = q.flat::<QE, QW>();
    #[unroll]
    for lp in 0..lines_per_lane {
        let dl = lp * plane_size + lane;
        if dl < d_lines {
            let qv = q_view.read(dl);
            #[unroll]
            for u in 0..KW::value() {
                q_reg[lp * kw + u] = f32::cast_from(extract_lane::<QE, QW>(qv, u));
            }
        } else {
            #[unroll]
            for u in 0..KW::value() {
                q_reg[lp * kw + u] = 0.0f32;
            }
        }
    }

    let mut m = neg_inf;
    let mut l = 0.0f32;
    let mut acc = Array::<f32>::new(comptime!(lines_per_lane * kw));
    #[unroll]
    for i in 0..comptime!(lines_per_lane * kw) {
        acc[i] = 0.0f32;
    }

    let causal_off = comptime!(match fast_score {
        AttentionFastScore::Scaled { causal_offset, .. } => causal_offset,
        AttentionFastScore::General => None,
    });
    let active_kv = if global_q < q_total {
        causal_kv_limit(global_q, kv_total, causal_off)
    } else {
        usize::new(0)
    };
    let chunk = active_kv.div_ceil(planes_kv);
    let kv_start = kv_plane * chunk;
    let kv_end = (kv_start + chunk).min(active_kv);

    let k_view = k.flat::<KE, KW>();
    let v_view = v.flat::<VE, VW>();
    let is_fast_scaled = comptime!(matches!(fast_score, AttentionFastScore::Scaled { .. }));
    let scale_val = comptime!(match fast_score {
        AttentionFastScore::Scaled { scale_bits, .. } => f32::from_bits(scale_bits),
        AttentionFastScore::General => 1.0f32,
    });

    for kv in kv_start..kv_end {
        let row_base = kv * d_lines;
        let mut dot_part = 0.0f32;
        #[unroll]
        for lp in 0..lines_per_lane {
            let dl = lp * plane_size + lane;
            if dl < d_lines {
                let kv_vec = k_view.read(row_base + dl);
                #[unroll]
                for u in 0..KW::value() {
                    dot_part += q_reg[lp * kw + u] * f32::cast_from(kv_vec.extract(u));
                }
            }
        }
        let raw = plane_sum(dot_part);
        let s = if comptime!(is_fast_scaled) {
            raw * scale_val
        } else {
            apply_score_expr(
                raw,
                cube,
                global_q,
                kv,
                scalars,
                q_dim,
                kv_dim,
                comptime!(score_expr.clone()),
            )
        };
        let valid = s > neg_inf;
        let m_new = select(valid, m.max(s), m);
        let alpha = select(
            valid && l > 0.0f32,
            fast_exp(m - m_new),
            select(valid, 0.0f32, 1.0f32),
        );
        let p = select(valid, fast_exp(s - m_new), 0.0f32);
        if valid {
            l = l * alpha + p;
            m = m_new;
        }
        #[unroll]
        for lp in 0..lines_per_lane {
            let dl = lp * plane_size + lane;
            if dl < d_lines {
                let vv_vec = v_view.read(row_base + dl);
                #[unroll]
                for u in 0..KW::value() {
                    let idx = lp * kw + u;
                    let v_val = f32::cast_from(extract_lane::<VE, VW>(vv_vec, u));
                    acc[idx] = acc[idx] * alpha + p * v_val;
                }
            }
        }
    }

    // Merge the `planes_kv` partial `(m, l, acc)` states through shared memory.
    let mut smem_m = Shared::<[f32]>::new_slice(planes_kv);
    let mut smem_l = Shared::<[f32]>::new_slice(planes_kv);
    let mut smem_o = Shared::<[f32]>::new_slice(comptime!(planes_kv * dv_ext));
    if lane == 0 {
        smem_m[kv_plane] = m;
        smem_l[kv_plane] = l;
    }
    let plane_o_base = kv_plane * dv_ext;
    #[unroll]
    for lp in 0..lines_per_lane {
        let dl = lp * plane_size + lane;
        if dl < d_lines {
            #[unroll]
            for u in 0..KW::value() {
                smem_o[plane_o_base + dl * kw + u] = acc[lp * kw + u];
            }
        }
    }
    sync_cube();

    if kv_plane == 0 && global_q < q_total {
        let mut m_all = neg_inf;
        for p_idx in 0..planes_kv {
            m_all = m_all.max(smem_m[p_idx]);
        }
        let mut l_all = 0.0f32;
        for p_idx in 0..planes_kv {
            let mp = smem_m[p_idx];
            let lp = smem_l[p_idx];
            if mp > neg_inf {
                l_all += lp * fast_exp(mp - m_all);
            }
        }
        let inv_l = select(l_all > 0.0f32, l_all.recip(), 0.0f32);
        let mut out_view = out.flat_mut::<OutE, OutW>();
        #[unroll]
        for lp in 0..lines_per_lane {
            let dl = lp * plane_size + lane;
            if dl < d_lines {
                #[unroll]
                for u in 0..KW::value() {
                    let col = dl * kw + u;
                    let mut o_sum = 0.0f32;
                    for p_idx in 0..planes_kv {
                        let mp = smem_m[p_idx];
                        if mp > neg_inf {
                            o_sum += smem_o[p_idx * dv_ext + col] * fast_exp(mp - m_all);
                        }
                    }
                    out_view.write(col, Vector::new(OutE::cast_from(o_sum * inv_l)));
                }
            }
        }
        if comptime!(emit_lse) && lane == 0 {
            let lse_val = select(l_all > 0.0f32, m_all + l_all.ln(), neg_inf);
            write_lse_scalar(lse_out, 0usize, lse_val);
        }
    }
}

// ---------------------------------------------------------------------------
// Path 2: Hardware Tensor Core MMA FlashAttention
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
#[cube]
fn softmax_window_step<PE: Numeric>(
    cube: &Region,
    scores_p: &Tile,
    probs_p: &mut Tile,
    m: &mut Array<f32>,
    l: &mut Array<f32>,
    correction: &mut Array<f32>,
    scalars: &Sequence<f32>,
    plane_q_origin: usize,
    kv_origin: usize,
    unmasked: bool,
    lane: usize,
    #[comptime] q_dim: Dimension,
    #[comptime] kv_dim: Dimension,
    #[comptime] q_total: usize,
    #[comptime] kv_total: usize,
    #[comptime] bq_plane: usize,
    #[comptime] bkv: usize,
    #[comptime] plane_size: usize,
    #[comptime] fast_score: AttentionFastScore,
    #[comptime] score_expr: Option<ExprTree>,
) {
    let scores_view = scores_p.flat::<f32, Const<1>>();
    let mut probs_view = probs_p.flat_mut::<PE, Const<1>>();
    let k_passes = comptime!(bkv.div_ceil(plane_size));
    let neg_inf = f32::new(f64::NEG_INFINITY);
    let scale_val = comptime!(match fast_score {
        AttentionFastScore::Scaled { scale_bits, .. } => f32::from_bits(scale_bits),
        AttentionFastScore::General => 1.0f32,
    });
    let scale_log2e = comptime!(scale_val * LOG2_E);

    if unmasked && comptime!(matches!(fast_score, AttentionFastScore::Scaled { .. })) {
        for r in 0..bq_plane {
            let row_base = r * bkv;
            let mut raw_vals = Array::<f32>::new(k_passes);
            let mut raw_max = neg_inf;
            #[unroll]
            for kp in 0..k_passes {
                let kl = kp * plane_size + lane;
                let s = if kl < bkv {
                    scores_view.read(row_base + kl).extract(0usize)
                } else {
                    neg_inf
                };
                raw_vals[kp] = s;
                raw_max = raw_max.max(s);
            }
            let m_tile = plane_max(raw_max) * scale_val;
            let m_prev = m[r];
            let m_new = m_prev.max(m_tile);
            let l_prev = l[r];
            let alpha = select(l_prev > 0.0f32, fast_exp(m_prev - m_new), 0.0f32);
            let m_new_log2e = m_new * LOG2_E;
            let mut p_sum_local = 0.0f32;
            #[unroll]
            for kp in 0..k_passes {
                let kl = kp * plane_size + lane;
                if kl < bkv {
                    let p = (raw_vals[kp] * scale_log2e - m_new_log2e).exp2();
                    p_sum_local += p;
                    probs_view.write(row_base + kl, Vector::new(PE::cast_from(p)));
                }
            }
            let l_tile = plane_sum(p_sum_local);
            m[r] = m_new;
            l[r] = l_prev * alpha + l_tile;
            correction[r] = alpha;
        }
    } else {
        for r in 0..bq_plane {
            let global_q = plane_q_origin + r;
            let row_base = r * bkv;
            let mut s_vals = Array::<f32>::new(k_passes);
            let mut row_max = neg_inf;
            #[unroll]
            for kp in 0..k_passes {
                let kl = kp * plane_size + lane;
                let global_kv = kv_origin + kl;
                let in_bounds = kl < bkv && global_kv < kv_total && global_q < q_total;
                let s = if in_bounds {
                    let raw = scores_view.read(row_base + kl).extract(0usize);
                    eval_score(
                        raw,
                        cube,
                        global_q,
                        global_kv,
                        scalars,
                        q_dim,
                        kv_dim,
                        fast_score,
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
                fast_exp(m_prev - m_new),
                select(has_visible, 0.0f32, 1.0f32),
            );
            let mut p_sum_local = 0.0f32;
            #[unroll]
            for kp in 0..k_passes {
                let kl = kp * plane_size + lane;
                if kl < bkv {
                    let s = s_vals[kp];
                    let p = select(has_visible && s > neg_inf, fast_exp(s - m_new), 0.0f32);
                    p_sum_local += p;
                    probs_view.write(row_base + kl, Vector::new(PE::cast_from(p)));
                }
            }
            let l_tile = plane_sum(p_sum_local);
            if has_visible {
                m[r] = m_new;
                l[r] = l_prev * alpha + l_tile;
            }
            correction[r] = alpha;
        }
    }
}

fn tiled_block_for_spaces(
    spaces: &[Space],
    edges: &[(Dimension, usize)],
) -> Vec<(Dimension, usize)> {
    let mut block = Vec::new();
    for space in spaces {
        for i in 0..space.rank() {
            let dim = space.dimension_at(i);
            if block.iter().any(|&(d, _)| d == dim) {
                continue;
            }
            let edge = edges.iter().find(|&&(d, _)| d == dim).map_or(1, |&(_, e)| e);
            block.push((dim, edge));
        }
    }
    block
}

#[allow(clippy::too_many_arguments)]
#[cube]
fn run_mma_attention(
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
    let fast_score = comptime!(config.fast_score);
    let score_expr = comptime!(config.score_expr.clone());
    let emit_lse = comptime!(config.emit_lse);

    let b_q = comptime!(bq_plane * plane_count);
    let d_ext = comptime!(q.space().extent(d_dim));
    let dv_ext = comptime!(out.space().extent(dv_dim));
    let (mma_m, kv_block, use_manual_mma) = comptime!(match config.mode {
        FlashAttentionMode::Mma {
            mma_m,
            mma_n,
            mma_k,
            use_manual_mma,
        } => {
            let kv_b = if mma_n >= mma_k { mma_n } else { mma_k };
            (mma_m, kv_b, use_manual_mma)
        }
        _ => (16, 16, false),
    });
    let define!(PE) = v.element();
    let neg_inf = f32::new(f64::NEG_INFINITY);

    let q_space = q.space();
    let k_space = k.space();
    let v_space = v.space();
    let block_edges = comptime!([
        (q_dim, mma_m),
        (kv_dim, kv_block),
        (d_dim, d_ext.min(64)),
        (dv_dim, dv_ext.min(64)),
    ]);
    let q_storage = comptime!(if use_manual_mma {
        StageStorage::Tiled {
            block: tiled_block_for_spaces(&[q_space], &block_edges),
            chunks: RowChunks::Swizzled,
            order: StageOrder::AsSource,
        }
    } else {
        StageStorage::STRIDED
    });
    let kv_storage = comptime!(if use_manual_mma {
        StageStorage::Tiled {
            block: tiled_block_for_spaces(&[k_space, v_space], &block_edges),
            chunks: RowChunks::Swizzled,
            order: StageOrder::AsSource,
        }
    } else {
        StageStorage::STRIDED
    });
    let scratch = comptime!(if use_manual_mma {
        Scratch::None
    } else {
        Scratch::WholeGrid
    });

    let walk = cube.walk();
    let mut staged_q = q.stage_for(&walk, q_storage, None);
    staged_q.copy_from(q);

    let scores = Tile::scratch::<f32>(
        &walk,
        comptime!(vec![q_dim, kv_dim]),
        StageStorage::STRIDED,
    );
    let probs = Tile::scratch::<PE>(
        &walk,
        comptime!(vec![q_dim, kv_dim]),
        StageStorage::STRIDED,
    );

    let mut sum = out.rescaled_accumulator::<f32>(&probs, v, Semiring::SumProd, scratch);
    sum.zero();

    let mut m = Array::<f32>::new(bq_plane);
    let mut l = Array::<f32>::new(bq_plane);
    let mut correction = Array::<f32>::new(bq_plane);
    #[unroll]
    for r in 0..bq_plane {
        m[r] = neg_inf;
        l[r] = 0.0f32;
        correction[r] = 1.0f32;
    }

    sync_cube();

    let mut stages = Stages::smem(&walk, k, v, kv_storage, pipelining, None);
    let q_origin = cube.origin(q_dim);
    let plane_id = (UNIT_POS / PLANE_DIM) as usize;
    let lane = UNIT_POS_PLANE as usize;
    let plane_q_origin = q_origin + plane_id * bq_plane;

    let causal_off = comptime!(match fast_score {
        AttentionFastScore::Scaled { causal_offset, .. } => causal_offset,
        AttentionFastScore::General => None,
    });
    let max_cube_q = (q_origin + b_q - 1usize).min(q_total - 1usize);
    let active_kv = if q_origin < q_total {
        causal_kv_limit(max_cube_q, kv_total, causal_off)
    } else {
        usize::new(0)
    };
    let active_steps = active_kv.div_ceil(bkv);
    let min_plane_kv_limit = if plane_q_origin < q_total {
        causal_kv_limit(plane_q_origin, kv_total, causal_off)
    } else {
        usize::new(0)
    };
    let plane_q_in_bounds = plane_q_origin + bq_plane <= q_total;

    let score_levels = comptime!(
        Levels::leaf(&[(q_dim, bq_plane), (kv_dim, bkv), (d_dim, d_ext)])
            .planes(&[(q_dim, plane_count)])
            .build()
    );

    stages.walk(walk.range(0usize, active_steps), |slot, stage| {
        slot.consume(|k_stage, v_stage| {
            let kv_origin = stage.origin(kv_dim);
            let unmasked = plane_q_in_bounds
                && kv_origin + bkv <= kv_total
                && kv_origin + bkv <= min_plane_kv_limit;
            for plane in stage {
                let q_p = staged_q.at(&plane);
                let k_p = k_stage.at(&plane);
                let v_p = v_stage.at(&plane);
                let scores_p = scores.at(&plane);
                let mut probs_p = probs.at(&plane);
                let sum_p = sum.at(&plane);

                let score_window = scores_p.with_levels(1usize, comptime!(score_levels.clone()));
                let q_s = q_p.with_levels(1usize, comptime!(score_levels.clone()));
                let k_s = k_p.with_levels(1usize, comptime!(score_levels.clone()));
                let mut logits = score_window.rescaled_accumulator::<f32>(
                    &q_s,
                    &k_s,
                    Semiring::SumProd,
                    scratch,
                );
                logits.zero();
                logits.mma_loading(&q_s, &k_s, FragmentLoads::Whole);
                logits.drained_into(&score_window);
                sync_plane();

                softmax_window_step::<PE>(
                    cube,
                    &scores_p,
                    &mut probs_p,
                    &mut m,
                    &mut l,
                    &mut correction,
                    scalars,
                    plane_q_origin,
                    kv_origin,
                    unmasked,
                    lane,
                    q_dim,
                    kv_dim,
                    q_total,
                    kv_total,
                    bq_plane,
                    bkv,
                    plane_size,
                    fast_score,
                    comptime!(score_expr.clone()),
                );
                sync_plane();

                sum_p.along(dv_dim).mul_every_slice(&correction);
                for step in plane.walk() {
                    sum_p.at(&step).mma(&probs_p.at(&step), &v_p.at(&step));
                }
            }
        });
    });

    stages.free();
    sync_cube();

    let mut inv_l = Array::<f32>::new(bq_plane);
    #[unroll]
    for r in 0..bq_plane {
        let lv = l[r];
        inv_l[r] = select(lv > 0.0f32, lv.recip(), 0.0f32);
    }
    for plane in cube.planes() {
        let sum_p = sum.at(&plane);
        sum_p.along(dv_dim).mul_every_slice(&inv_l);
        sum_p.drained_into(&out.at(&plane));
    }
    if comptime!(emit_lse) && lane == 0 {
        for r in 0..bq_plane {
            let local_q = plane_id * bq_plane + r;
            let global_q = q_origin + local_q;
            if global_q < q_total {
                let lv = l[r];
                let lse_val = select(lv > 0.0f32, m[r] + lv.ln(), neg_inf);
                write_lse_scalar(lse_out, local_q, lse_val);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Path 2b: In-register manual-MMA FlashAttention (zero score/prob smem)
// ---------------------------------------------------------------------------

#[derive(CubeType, Clone, Copy, Debug, PartialEq, Eq)]
struct CausalMaskBias {
    q_origin: usize,
    kv_origin: usize,
    #[cube(comptime)]
    q_dim: Dimension,
    #[cube(comptime)]
    kv_dim: Dimension,
    #[cube(comptime)]
    q_total: usize,
    #[cube(comptime)]
    kv_total: usize,
    #[cube(comptime)]
    causal_offset: Option<i32>,
}

#[cube]
impl Recipe<f32> for CausalMaskBias {
    fn evaluate(&self, coords: &RecipeCoords) -> f32 {
        let gq = self.q_origin + usize::cast_from(coords.along(self.q_dim));
        let gkv = self.kv_origin + usize::cast_from(coords.along(self.kv_dim));
        let in_b = gq < comptime!(self.q_total) && gkv < comptime!(self.kv_total);
        let vis = match comptime!(self.causal_offset) {
            None => in_b,
            Some(off) => {
                if comptime!(off >= 0) {
                    in_b && gkv <= gq + comptime!(off as usize)
                } else {
                    in_b && gkv + comptime!(off.unsigned_abs() as usize) <= gq
                }
            }
        };
        select(vis, 0.0f32, f32::min_value())
    }
}

impl Reads for CausalMaskBiasExpand {
    fn reads(&self, _scope: &cubecl::ir::Scope, dimension: Dimension) -> bool {
        dimension == self.q_dim || dimension == self.kv_dim
    }
}

#[allow(clippy::too_many_arguments)]
#[cube]
fn run_mma_fragments_attention(
    cube: &Region,
    q: &Tile,
    k: &Tile,
    v: &Tile,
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
    let pipelining = comptime!(config.pipelining);
    let emit_lse = comptime!(config.emit_lse);
    let (scale_val, causal_off) = comptime!(match config.fast_score {
        AttentionFastScore::Scaled {
            scale_bits,
            causal_offset,
        } => (f32::from_bits(scale_bits), causal_offset),
        AttentionFastScore::General => (1.0f32, None),
    });
    let (mma_m, kv_block) = comptime!(match config.mode {
        FlashAttentionMode::MmaFragments {
            mma_m,
            mma_n,
            mma_k,
        } => (mma_m, if mma_n >= mma_k { mma_n } else { mma_k }),
        _ => (16, 16),
    });

    let b_q = comptime!(bq_plane * plane_count);
    let d_ext = comptime!(q.space().extent(d_dim));
    let dv_ext = comptime!(out.space().extent(dv_dim));
    let define!(PE) = v.element();

    let q_space = q.space();
    let k_space = k.space();
    let v_space = v.space();
    let block_edges = comptime!([
        (q_dim, mma_m),
        (kv_dim, kv_block),
        (d_dim, d_ext.min(64)),
        (dv_dim, dv_ext.min(64)),
    ]);
    let q_storage = comptime!(StageStorage::Tiled {
        block: tiled_block_for_spaces(&[q_space], &block_edges),
        chunks: RowChunks::Swizzled,
        order: StageOrder::AsSource,
    });
    let kv_storage = comptime!(StageStorage::Tiled {
        block: tiled_block_for_spaces(&[k_space, v_space], &block_edges),
        chunks: RowChunks::Swizzled,
        order: StageOrder::AsSource,
    });

    let walk = cube.walk();
    let mut staged_q = q.stage_for(&walk, q_storage, None);
    staged_q.copy_from(q);

    let logits = Tile::stage_accumulator::<f32>(&walk, comptime!(vec![q_dim, kv_dim]), &staged_q);
    let mut softmax = OnlineSoftmax::<f32>::along(&logits, kv_dim);
    let mut sum = out.rescaled_accumulator::<f32>(&logits, v, Semiring::SumProd, Scratch::None);
    sum.zero();

    sync_cube();

    let mut stages = Stages::smem(&walk, k, v, kv_storage, pipelining, None);
    let q_origin = cube.origin(q_dim);
    let plane_id = (UNIT_POS / PLANE_DIM) as usize;
    let plane_q_origin = q_origin + plane_id * bq_plane;
    let max_cube_q = (q_origin + b_q - 1usize).min(q_total - 1usize);
    let active_kv = if q_origin < q_total {
        causal_kv_limit(max_cube_q, kv_total, causal_off)
    } else {
        usize::new(0)
    };
    let active_steps = active_kv.div_ceil(bkv);
    let min_plane_kv_limit = if plane_q_origin < q_total {
        causal_kv_limit(plane_q_origin, kv_total, causal_off)
    } else {
        usize::new(0)
    };
    let plane_q_in_bounds = plane_q_origin + bq_plane <= q_total;
    let bias_space = comptime!(Space::new(&[(q_dim, bq_plane), (kv_dim, bkv)]));
    let zero_bias = Procedural::zero::<f32>(comptime!(bias_space.clone())).tile::<f32>();

    stages.walk(walk.range(0usize, active_steps), |slot, stage| {
        slot.consume(|k_stage, v_stage| {
            let kv_origin = stage.origin(kv_dim);
            let unmasked = plane_q_in_bounds
                && kv_origin + bkv <= kv_total
                && kv_origin + bkv <= min_plane_kv_limit;
            for plane in stage {
                let mut logits_p = logits.at(&plane);
                logits_p.reset();
                logits_p.mma_loading(
                    &staged_q.at(&plane),
                    &k_stage.at(&plane),
                    pipelining.fragments,
                );
                let correction = if unmasked {
                    softmax.step(&logits_p, &zero_bias, scale_val)
                } else {
                    let masked_bias = Procedural::new::<f32, CausalMaskBias>(
                        comptime!(bias_space.clone()),
                        CausalMaskBias {
                            q_origin: plane_q_origin,
                            kv_origin,
                            q_dim,
                            kv_dim,
                            q_total,
                            kv_total,
                            causal_offset: causal_off,
                        },
                    )
                    .tile::<f32>();
                    softmax.step(&logits_p, &masked_bias, scale_val)
                };
                let mut sum_p = sum.at(&plane);
                sum_p.along(dv_dim).mul(&correction);
                let probs_p = logits_p.cast::<PE>();
                sum_p.mma_loading(&probs_p, &v_stage.at(&plane), pipelining.fragments);
            }
        });
    });

    stages.free();
    sync_cube();

    let normalizer = softmax.recip_l();
    for plane in cube.planes() {
        let sum_p = sum.at(&plane);
        sum_p.along(dv_dim).mul(&normalizer);
        sum_p.drained_into(&out.at(&plane));
        if comptime!(emit_lse) {
            softmax.store_logsumexp(&logits.at(&plane), &mut lse_out.at(&plane));
        }
    }
}

// ---------------------------------------------------------------------------
// Path 3: Upgraded SIMT FlashAttention (causal skip, fast exp2, K/V row reuse)
// ---------------------------------------------------------------------------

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

/// Compute `bq_plane` dot products `Q[plane_r, :] . K[k_local, :]` reading `K[k_local, :]` once.
#[allow(clippy::too_many_arguments)]
#[cube]
fn dot_q_k_multi_row(
    q_smem: &Shared<[f32]>,
    plane_q_base: usize,
    k_stage: &Tile,
    k_local: usize,
    dots: &mut Array<f32>,
    kp: usize,
    #[comptime] bq_plane: usize,
    #[comptime] k_passes: usize,
    #[comptime] d_extent: usize,
) {
    let define!(KE) = k_stage.element();
    let size!(KW) = k_stage.vector_size();
    let k_view = k_stage.flat::<KE, KW>();
    let k_w = KW::value();

    let mut local = Array::<f32>::new(bq_plane);
    #[unroll]
    for r in 0..bq_plane {
        local[r] = 0.0f32;
    }

    if comptime!(d_extent.is_multiple_of(k_w)) {
        let d_lines = comptime!(d_extent / k_w);
        let k_line_base = k_local * d_lines;
        for dl in 0..d_lines {
            let k_vec = k_view.read(k_line_base + dl);
            let d_base = dl * k_w;
            #[unroll]
            for u in 0..KW::value() {
                let kv = f32::cast_from(k_vec.extract(u));
                let d_idx = d_base + u;
                #[unroll]
                for r in 0..bq_plane {
                    local[r] += q_smem[(plane_q_base + r) * d_extent + d_idx] * kv;
                }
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
            #[unroll]
            for r in 0..bq_plane {
                local[r] += q_smem[(plane_q_base + r) * d_extent + d] * kv;
            }
        }
    }

    #[unroll]
    for r in 0..bq_plane {
        dots[r * k_passes + kp] = local[r];
    }
}

/// Accumulate `P[0..bq_plane, 0..v_valid] @ V[0..v_valid, col_base..]` reading `V` once per `k`.
#[allow(clippy::too_many_arguments)]
#[cube]
fn accumulate_pv_multi_row(
    v_stage: &Tile,
    p_smem: &Shared<[f32]>,
    p_plane_base: usize,
    acc: &mut Array<f32>,
    v_valid: usize,
    lane: usize,
    #[comptime] bq_plane: usize,
    #[comptime] bkv: usize,
    #[comptime] dv_extent: usize,
    #[comptime] dv_per_lane: usize,
) {
    let define!(VE) = v_stage.element();
    let size!(VW) = v_stage.vector_size();
    let vw = VW::value();
    let v_view = v_stage.flat::<VE, VW>();
    let col_base = lane * dv_per_lane;
    let one_vec_per_lane =
        comptime!(dv_extent.is_multiple_of(vw) && vw.is_multiple_of(dv_per_lane));
    let multi_vec_per_lane =
        comptime!(dv_extent.is_multiple_of(vw) && dv_per_lane.is_multiple_of(vw));

    if comptime!(one_vec_per_lane) {
        if col_base < dv_extent {
            let dv_vlines = comptime!(dv_extent / vw);
            let col_line = col_base / vw;
            let sub_base = col_base % vw;
            for k_local in 0..v_valid {
                let v_vec = v_view.read(k_local * dv_vlines + col_line);
                #[unroll]
                for r in 0..bq_plane {
                    let p_k = p_smem[p_plane_base + r * bkv + k_local];
                    let r_acc = r * dv_per_lane;
                    #[unroll]
                    for j in 0..dv_per_lane {
                        let v_val = f32::cast_from(extract_lane::<VE, VW>(v_vec, sub_base + j));
                        acc[r_acc + j] += p_k * v_val;
                    }
                }
            }
        }
    } else if comptime!(multi_vec_per_lane) {
        if col_base < dv_extent {
            let dv_vlines = comptime!(dv_extent / vw);
            let chunks = comptime!(dv_per_lane / vw);
            let col_line_base = col_base / vw;
            for k_local in 0..v_valid {
                let row_line = k_local * dv_vlines + col_line_base;
                #[unroll]
                for c in 0..chunks {
                    let v_vec = v_view.read(row_line + c);
                    #[unroll]
                    for r in 0..bq_plane {
                        let p_k = p_smem[p_plane_base + r * bkv + k_local];
                        let r_acc = r * dv_per_lane + c * vw;
                        #[unroll]
                        for u in 0..VW::value() {
                            let v_val = f32::cast_from(v_vec.extract(u));
                            acc[r_acc + u] += p_k * v_val;
                        }
                    }
                }
            }
        }
    } else {
        for k_local in 0..v_valid {
            let v_row_elem = k_local * dv_extent;
            #[unroll]
            for j in 0..dv_per_lane {
                let dv_col = col_base + j;
                if dv_col < dv_extent {
                    let v_idx = v_row_elem + dv_col;
                    let v_val = f32::cast_from(extract_lane::<VE, VW>(
                        v_view.read(v_idx / VW::value()),
                        v_idx % VW::value(),
                    ));
                    #[unroll]
                    for r in 0..bq_plane {
                        let p_k = p_smem[p_plane_base + r * bkv + k_local];
                        acc[r * dv_per_lane + j] += p_k * v_val;
                    }
                }
            }
        }
    }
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
) {
    let mut out_view = out.flat_mut::<OutE, OutW>();
    let row_base = local_q * dv_extent;
    let col_base = lane * dv_per_lane;
    #[unroll]
    for j in 0..dv_per_lane {
        let dv_col = col_base + j;
        if dv_col < dv_extent {
            let val = OutE::cast_from(acc[r_acc_base + j] * inv_l);
            out_view.write(row_base + dv_col, Vector::new(val));
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[cube]
fn run_simt_attention(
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
    let fast_score = comptime!(config.fast_score);
    let score_expr = comptime!(config.score_expr.clone());
    let emit_lse = comptime!(config.emit_lse);

    let b_q = comptime!(bq_plane * plane_count);
    let d_extent = comptime!(q.space().extent(d_dim));
    let dv_extent = comptime!(out.space().extent(dv_dim));
    let size!(OutW) = out.vector_size();
    let dv_per_lane = comptime!(dv_extent.div_ceil(plane_size));
    let k_passes = comptime!(bkv.div_ceil(plane_size));
    let neg_inf = f32::new(f64::NEG_INFINITY);

    let mut q_smem = Shared::<[f32]>::new_slice(comptime!(b_q * d_extent));
    stage_query_to_smem(q, &mut q_smem, b_q, d_extent);

    // Per-plane softmax probability scratch holding all `bq_plane` rows so V is read once per k.
    let mut p_smem = Shared::<[f32]>::new_slice(comptime!(plane_count * bq_plane * bkv));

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
    let plane_q_base = plane_id * bq_plane;
    let p_plane_base = plane_id * bq_plane * bkv;

    let causal_off = comptime!(match fast_score {
        AttentionFastScore::Scaled { causal_offset, .. } => causal_offset,
        AttentionFastScore::General => None,
    });
    let max_cube_q = (q_origin + b_q - 1usize).min(q_total - 1usize);
    let active_kv = if q_origin < q_total {
        causal_kv_limit(max_cube_q, kv_total, causal_off)
    } else {
        usize::new(0)
    };
    let active_steps = active_kv.div_ceil(bkv);

    let scale_val = comptime!(match fast_score {
        AttentionFastScore::Scaled { scale_bits, .. } => f32::from_bits(scale_bits),
        AttentionFastScore::General => 1.0f32,
    });
    let scale_log2e = comptime!(scale_val * LOG2_E);
    let plane_q_origin = q_origin + plane_q_base;
    let min_plane_kv_limit = if plane_q_origin < q_total {
        causal_kv_limit(plane_q_origin, kv_total, causal_off)
    } else {
        usize::new(0)
    };
    let plane_q_in_bounds = plane_q_origin + bq_plane <= q_total;

    stages.walk(walk.range(0usize, active_steps), |slot, stage| {
        slot.consume(|k_stage, v_stage| {
            let kv_origin = stage.origin(kv_dim);
            let unmasked = plane_q_in_bounds
                && kv_origin + bkv <= kv_total
                && kv_origin + bkv <= min_plane_kv_limit;

            // Compute Q @ K^T for all `bq_plane` rows together, reading each K row once.
            let mut dots = Array::<f32>::new(comptime!(bq_plane * k_passes));
            #[unroll]
            for kp in 0..k_passes {
                let k_local = kp * plane_size + lane;
                if k_local < bkv && kv_origin + k_local < kv_total {
                    dot_q_k_multi_row(
                        &q_smem,
                        plane_q_base,
                        k_stage,
                        k_local,
                        &mut dots,
                        kp,
                        bq_plane,
                        k_passes,
                        d_extent,
                    );
                } else {
                    #[unroll]
                    for r in 0..bq_plane {
                        dots[r * k_passes + kp] = neg_inf;
                    }
                }
            }

            // Online softmax for each of the `bq_plane` rows, populating `p_smem` and rescaling `acc`.
            if unmasked && comptime!(matches!(fast_score, AttentionFastScore::Scaled { .. })) {
                #[unroll]
                for r in 0..bq_plane {
                    let mut raw_max = neg_inf;
                    #[unroll]
                    for kp in 0..k_passes {
                        let kl = kp * plane_size + lane;
                        let raw = select(kl < bkv, dots[r * k_passes + kp], neg_inf);
                        raw_max = raw_max.max(raw);
                    }
                    let m_tile = plane_max(raw_max) * scale_val;
                    let m_prev = m[r];
                    let m_new = m_prev.max(m_tile);
                    let l_prev = l[r];
                    let alpha = select(l_prev > 0.0f32, fast_exp(m_prev - m_new), 0.0f32);
                    let m_new_log2e = m_new * LOG2_E;
                    let mut p_sum_local = 0.0f32;
                    #[unroll]
                    for kp in 0..k_passes {
                        let kl = kp * plane_size + lane;
                        if kl < bkv {
                            let p = (dots[r * k_passes + kp] * scale_log2e - m_new_log2e).exp2();
                            p_sum_local += p;
                            p_smem[p_plane_base + r * bkv + kl] = p;
                        }
                    }
                    l[r] = l_prev * alpha + plane_sum(p_sum_local);
                    m[r] = m_new;
                    let r_acc = r * dv_per_lane;
                    #[unroll]
                    for j in 0..dv_per_lane {
                        acc[r_acc + j] *= alpha;
                    }
                }
            } else {
                #[unroll]
                for r in 0..bq_plane {
                    let global_q = plane_q_origin + r;
                    let mut s_vals = Array::<f32>::new(k_passes);
                    let mut row_max = neg_inf;
                    #[unroll]
                    for kp in 0..k_passes {
                        let kl = kp * plane_size + lane;
                        let global_kv = kv_origin + kl;
                        let s = if kl < bkv && global_kv < kv_total && global_q < q_total {
                            eval_score(
                                dots[r * k_passes + kp],
                                cube,
                                global_q,
                                global_kv,
                                scalars,
                                q_dim,
                                kv_dim,
                                fast_score,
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
                        fast_exp(m_prev - m_new),
                        select(has_visible, 0.0f32, 1.0f32),
                    );
                    let mut p_sum_local = 0.0f32;
                    #[unroll]
                    for kp in 0..k_passes {
                        let kl = kp * plane_size + lane;
                        if kl < bkv {
                            let s = s_vals[kp];
                            let p = select(has_visible && s > neg_inf, fast_exp(s - m_new), 0.0f32);
                            p_sum_local += p;
                            p_smem[p_plane_base + r * bkv + kl] = p;
                        }
                    }
                    let l_tile = plane_sum(p_sum_local);
                    if has_visible {
                        l[r] = l_prev * alpha + l_tile;
                        m[r] = m_new;
                    }
                    let r_acc = r * dv_per_lane;
                    #[unroll]
                    for j in 0..dv_per_lane {
                        acc[r_acc + j] *= alpha;
                    }
                }
            }

            sync_plane();
            let v_valid = (kv_total - kv_origin).min(bkv);
            accumulate_pv_multi_row(
                v_stage,
                &p_smem,
                p_plane_base,
                &mut acc,
                v_valid,
                lane,
                bq_plane,
                bkv,
                dv_extent,
                dv_per_lane,
            );
            sync_plane();
        });
    });

    stages.free();

    let define!(OutE) = out.element();
    for r in 0..bq_plane {
        let local_q = plane_q_base + r;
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
            );
            if comptime!(emit_lse) && lane == 0 {
                let lse_val = select(l_val > 0.0f32, m[r] + l_val.ln(), neg_inf);
                write_lse_scalar(lse_out, local_q, lse_val);
            }
        }
    }
}

/// Entry point dispatching [`CubeFlashAttentionMicrokernel`] at compile time to its chosen mode.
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
    match comptime!(config.mode) {
        FlashAttentionMode::DecodeKvSplit { planes_kv } => {
            run_decode_kv_split(cube, q, k, v, scalars, out, lse_out, config, planes_kv);
        }
        FlashAttentionMode::Mma { .. } => {
            run_mma_attention(cube, q, k, v, scalars, out, lse_out, config);
        }
        FlashAttentionMode::MmaFragments { .. } => {
            run_mma_fragments_attention(cube, q, k, v, out, lse_out, config);
        }
        FlashAttentionMode::Simt => {
            run_simt_attention(cube, q, k, v, scalars, out, lse_out, config);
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
            fast_score: comptime!(config.fast_score),
            mode: comptime!(config.mode),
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
            fast_score: self.fast_score,
            mode: self.mode,
        });
        cube_flash_attention_microkernel(cube, q, k, v, scalars, out, lse_out, cfg);
    }
}
