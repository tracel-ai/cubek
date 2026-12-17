//! Walked high-performance stage preparers (`StreamedAttention`, `CubeStaged` GEMM, and
//! `PlaneShuffle` walked GEMV) compiling `ProblemComposition` stages onto `cubecl-tile`'s
//! `Stages`, `Pipelining`, `Tile::accumulator`, and `Tile::register_accumulator` primitives.

use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::launch::Decline;
use cubecl::tile::stage::Pipelining;
use cubecl::tile::{Dimension, Levels, Partitioning, Scratch, Semiring, StageStorage};
use cubek_microkernel::contract::CubeStagedContractMicrokernel;
use cubek_microkernel::reduce::{
    AttentionFastScore, CubeFlashAttentionMicrokernel, FlashAttentionMode,
};
use cubek_std::Hardware;
use cubek_std::expr::{BinaryOp, ExprInput, ExprNode, ExprTree, ReductionAlgebra, UnaryOp};
use cubek_std::microkernel::{ArithmeticInstruction, CubeFootprint, KernelEstimate, UnitWork};
use cubek_std::routine::{CubeResources, Grid};
use cubek_std::scope::Scope;

use crate::plan::{
    ContractChoice, ContractMicrokernelKind, KernelPlan, MicrokernelCall, MicrokernelComposition,
    ProblemFormats, StandardCall, TileBinding,
};
use crate::problem::{ProblemComposition, ProblemNode, ValueId};
use crate::routines::preparer::{PreparedStage, StagePreparer};

/// Extracted structural parameters of a 2-D or batched matrix contraction (`[B.., M, K] @ [B.., K, N]`).
struct MatrixContractPattern {
    batch_dims: Vec<Dimension>,
    m_dim: Dimension,
    n_dim: Dimension,
    k_dim: Dimension,
    semiring: Semiring,
    lhs: ValueId,
    rhs: ValueId,
    prod: ValueId,
    /// Optional single-node pointwise epilogue `Map` consuming `prod`.
    epilogue: Option<(Vec<ValueId>, ExprTree, ValueId)>,
}

/// Extracted structural parameters of a `KV`-streaming FlashAttention subgraph.
struct AttentionPattern {
    batch_dims: Vec<Dimension>,
    q_dim: Dimension,
    kv_dim: Dimension,
    d_dim: Dimension,
    dv_dim: Dimension,
    q: ValueId,
    k: ValueId,
    v: ValueId,
    out: ValueId,
    lse_out: Option<ValueId>,
    score_expr: Option<ExprTree>,
}

/// Attempt to prepare a `CubeRoutine` stage as a single-launch `KV`-streaming FlashAttention
/// kernel (`CubeFlashAttentionMicrokernel` over `Stages::smem` + `walk_every(&[KV])`).
///
/// Returns `Ok(Some(stage))` when the stage matches the attention pattern and fits shared memory,
/// `Ok(None)` when the stage is not an attention subgraph, or `Err(Decline)` when attention
/// matched but cannot fit hardware limits.
pub(crate) fn try_prepare_streamed_attention<E: Clone>(
    hw: &Hardware,
    problem: &ProblemComposition<E>,
    formats: &ProblemFormats,
    plane_count: u32,
    plane_size: u32,
    region_extents: &[(Dimension, u32)],
    value_alignment_ceilings: Option<&[usize]>,
) -> Result<Option<PreparedStage<E>>, Decline> {
    let Some(pat) = match_attention_pattern(problem) else {
        return Ok(None);
    };
    if (0..problem.space.rank()).any(|i| problem.space.extent(problem.space.dimension_at(i)) == 0) {
        return Err(Decline::Unserved {
            why: "zero-extent dimension is not served by streamed FlashAttention",
        });
    }
    let q_len = problem.space.extent(pat.q_dim);
    let kv_len = problem.space.extent(pat.kv_dim);
    let d_ext = problem.space.extent(pat.d_dim);
    let dv_ext = problem.space.extent(pat.dv_dim);
    let q_elem = formats.elem_for_value(problem, pat.q);
    let k_elem = formats.elem_for_value(problem, pat.k);
    let v_elem = formats.elem_for_value(problem, pat.v);
    let k_bytes = k_elem.size();
    let v_bytes = v_elem.size();
    let smem_budget = hw.shared_memory_budget();
    let ps = plane_size as usize;
    let max_units = hw.properties.hardware.max_units_per_cube as usize;
    let fast_score = extract_fast_score(pat.score_expr.as_ref(), pat.q_dim, pat.kv_dim);
    const TMA_ALIGN_PAD_BYTES: usize = 256;

    // 1a. Multi-plane KV-split register-resident decode for short query lengths (`Q <= 4`).
    if q_len <= 4 && d_ext == dv_ext && ps > 0 {
        let mut planes_kv = (plane_count as usize).min(16);
        while planes_kv > 1
            && (!kv_len.is_multiple_of(planes_kv)
                || kv_len / planes_kv < 4
                || planes_kv * ps > max_units
                || planes_kv * (dv_ext + 2) * 4 + TMA_ALIGN_PAD_BYTES > smem_budget)
        {
            planes_kv /= 2;
        }
        let shared_bytes = planes_kv * (dv_ext + 2) * 4 + TMA_ALIGN_PAD_BYTES;
        if planes_kv >= 2
            && kv_len.is_multiple_of(planes_kv)
            && planes_kv * ps <= max_units
            && shared_bytes <= smem_budget
        {
            let mut builder = Levels::leaf(&[
                (pat.q_dim, 1),
                (pat.kv_dim, kv_len / planes_kv),
                (pat.d_dim, d_ext),
                (pat.dv_dim, dv_ext),
            ])
            .planes(&[(pat.kv_dim, planes_kv)])
            .cubes(&[pat.q_dim]);
            if !pat.batch_dims.is_empty() {
                builder = builder.batches(&pat.batch_dims);
            }
            let partitioning = Partitioning::new(problem.space.clone(), builder.build());
            let mut widths = StagePreparer::resolve_widths_for_leaf(
                hw,
                problem,
                formats,
                &partitioning,
                value_alignment_ceilings,
            );
            // Match Q/K/V vector widths so every lane holds `d_lines / ps` coalesced vectors.
            let min_qkv_w = widths[usize::from(pat.q.0)]
                .min(widths[usize::from(pat.k.0)])
                .min(widths[usize::from(pat.v.0)])
                .max(1);
            let target_w = if d_ext >= ps && d_ext.is_multiple_of(ps) {
                largest_pow2_divisor_walked(d_ext / ps, min_qkv_w)
            } else {
                1
            };
            widths[usize::from(pat.q.0)] = target_w;
            widths[usize::from(pat.k.0)] = target_w;
            widths[usize::from(pat.v.0)] = target_w;
            widths[usize::from(pat.out.0)] = 1;
            if let Some(lse) = pat.lse_out {
                widths[usize::from(lse.0)] = 1;
            }
            let config = CubeFlashAttentionMicrokernel::new(
                pat.q_dim,
                pat.kv_dim,
                pat.d_dim,
                pat.dv_dim,
                q_len,
                kv_len,
                1,
                kv_len / planes_kv,
                planes_kv,
                ps,
                Pipelining::SINGLE,
                pat.score_expr,
                pat.lse_out.is_some(),
            )
            .with_fast_score(fast_score)
            .with_mode(FlashAttentionMode::DecodeKvSplit { planes_kv });
            return finalize_streamed_attention(
                hw,
                problem,
                formats,
                pat.q,
                pat.k,
                pat.v,
                pat.out,
                pat.lse_out,
                partitioning,
                widths,
                config,
                plane_size,
                shared_bytes,
                ArithmeticInstruction::Vector,
            )
            .map(Some);
        }
    }

    // 1b. Hardware Tensor Core MMA FlashAttention for prefill (`q_len >= mma_m`).
    // Prefer manual `mma` (e.g. `16x8x16` on Ampere/Ada) over `cmma` so `rescaled_accumulator`
    // rescales fragments in registers without shared-memory scratch bounces.
    let f32_ty = ElemType::Float(FloatKind::F32);
    let f16_ty = ElemType::Float(FloatKind::F16);
    let bf16_ty = ElemType::Float(FloatKind::BF16);
    let mma_pick = find_manual_mma(hw, q_elem, q_elem, f32_ty)
        .map(|s| (s, true))
        .or_else(|| find_hardware_mma(hw, q_elem, q_elem, f32_ty).map(|s| (s, false)));

    // 1b. In-register manual-MMA FlashAttention (`Tile::stage_accumulator` + `OnlineSoftmax::along`)
    // when the target lays out `f32` MMA accumulators identically to `A` fragments (zero score/prob
    // shared memory and zero intra-step plane barriers).
    if q_elem == k_elem
        && k_elem == v_elem
        && (q_elem == f16_ty || q_elem == bf16_ty)
        && hw.target.mma.accumulator_as_a().is_some()
        && matches!(fast_score, AttentionFastScore::Scaled { .. })
        && let Some(((mma_m, mma_n, mma_k), true)) = mma_pick
        && q_len >= mma_m
        && kv_len >= mma_k
        && d_ext.is_multiple_of(mma_k)
        && dv_ext.is_multiple_of(mma_n)
        && formats.accum == f32_ty
    {
        let kv_step_gcd = lcm_usize(mma_n, mma_k);
        let q_bytes = q_elem.size();
        let max_planes = (plane_count as usize).min(4).min(q_len.div_ceil(mma_m)).max(1);
        let tile_hint = region_extents
            .iter()
            .find(|&&(d, _)| d == pat.q_dim)
            .map_or(4, |&(_, e)| e);
        let bkv_candidates: &[usize] = if tile_hint > 4 {
            &[32, 64, 16]
        } else {
            &[64, 32, 16]
        };
        let bq_plane = mma_m;
        let eff_planes = max_planes.min(q_len.div_ceil(bq_plane)).max(1);
        if eff_planes * ps <= max_units {
            let mut chosen_frag = None;
            for &bkv in bkv_candidates {
                if !bkv.is_multiple_of(kv_step_gcd) || bkv > kv_len.next_power_of_two() {
                    continue;
                }
                let q_smem = (bq_plane * eff_planes) * d_ext * q_bytes + TMA_ALIGN_PAD_BYTES;
                let one_stage =
                    bkv * d_ext * k_bytes + bkv * dv_ext * v_bytes + TMA_ALIGN_PAD_BYTES;
                if q_smem + 2 * one_stage <= smem_budget {
                    chosen_frag = Some((bkv, Pipelining::DOUBLE, q_smem + 2 * one_stage));
                    break;
                }
                if chosen_frag.is_none() && q_smem + one_stage <= smem_budget {
                    chosen_frag = Some((bkv, Pipelining::SINGLE, q_smem + one_stage));
                }
            }
            if let Some((bkv, pipelining, shared_bytes)) = chosen_frag {
                let mut builder = Levels::leaf(&[
                    (pat.q_dim, bq_plane),
                    (pat.kv_dim, bkv),
                    (pat.d_dim, d_ext),
                    (pat.dv_dim, dv_ext),
                ])
                .planes(&[(pat.q_dim, eff_planes)])
                .walk_every(&[pat.kv_dim])
                .cubes(&[pat.q_dim]);
                if !pat.batch_dims.is_empty() {
                    builder = builder.batches(&pat.batch_dims);
                }
                let partitioning = Partitioning::new(problem.space.clone(), builder.build());
                let mut widths = StagePreparer::resolve_widths_for_leaf(
                    hw,
                    problem,
                    formats,
                    &partitioning,
                    value_alignment_ceilings,
                );
                widths[usize::from(pat.out.0)] = 1;
                if let Some(lse) = pat.lse_out {
                    widths[usize::from(lse.0)] = 1;
                }
                let config = CubeFlashAttentionMicrokernel::new(
                    pat.q_dim,
                    pat.kv_dim,
                    pat.d_dim,
                    pat.dv_dim,
                    q_len,
                    kv_len,
                    bq_plane,
                    bkv,
                    eff_planes,
                    ps,
                    pipelining,
                    pat.score_expr,
                    pat.lse_out.is_some(),
                )
                .with_fast_score(fast_score)
                .with_mode(FlashAttentionMode::MmaFragments {
                    mma_m,
                    mma_n,
                    mma_k,
                });
                return finalize_streamed_attention(
                    hw,
                    problem,
                    formats,
                    pat.q,
                    pat.k,
                    pat.v,
                    pat.out,
                    pat.lse_out,
                    partitioning,
                    widths,
                    config,
                    plane_size,
                    shared_bytes,
                    ArithmeticInstruction::Matrix,
                )
                .map(Some);
            }
        }
    }
    if q_elem == k_elem
        && k_elem == v_elem
        && let Some(((mma_m, mma_n, mma_k), use_manual_mma)) = mma_pick
        && q_len >= mma_m
        && kv_len >= mma_n
        && kv_len >= mma_k
        && d_ext.is_multiple_of(mma_k)
        && d_ext.is_multiple_of(mma_n)
        && dv_ext.is_multiple_of(mma_n)
        && formats.accum == f32_ty
    {
        let kv_step_gcd = lcm_usize(mma_n, mma_k);
        let q_bytes = q_elem.size();
        let batch_total: usize = pat
            .batch_dims
            .iter()
            .map(|&d| problem.space.extent(d))
            .product::<usize>()
            .max(1);
        let target_cubes = (hw.properties.hardware.num_streaming_multiprocessors.unwrap_or(16)
            as usize)
            .max(8);
        let mut max_planes = (plane_count as usize).min(8).min(q_len.div_ceil(mma_m)).max(1);
        // Keep enough query-block cubes for 2+ waves across SMs (especially under causal load skew).
        while max_planes > 2 && batch_total * q_len.div_ceil(mma_m * max_planes) < target_cubes * 2
        {
            max_planes /= 2;
        }
        let tile_hint = region_extents
            .iter()
            .find(|&&(d, _)| d == pat.q_dim)
            .map_or(4, |&(_, e)| e);
        let bkv_candidates: &[usize] = if tile_hint > 4 {
            &[32, 64, 16]
        } else {
            &[64, 32, 16]
        };
        let bq_candidates: &[usize] = if mma_m >= 16 { &[16, 32] } else { &[8, 16] };
        let mut chosen_double = None;
        let mut chosen_single = None;
        'mma_search: for &bkv in bkv_candidates {
            if !bkv.is_multiple_of(kv_step_gcd) || bkv > kv_len.next_power_of_two() {
                continue;
            }
            for &bq_plane in bq_candidates {
                if !bq_plane.is_multiple_of(mma_m) {
                    continue;
                }
                let eff_planes = max_planes.min(q_len.div_ceil(bq_plane)).max(1);
                if eff_planes * ps > max_units {
                    continue;
                }
                let b_q = bq_plane * eff_planes;
                let q_smem = b_q * d_ext * q_bytes + TMA_ALIGN_PAD_BYTES;
                let scores_smem = eff_planes * bq_plane * bkv * 4 + TMA_ALIGN_PAD_BYTES;
                let probs_smem = eff_planes * bq_plane * bkv * v_bytes + TMA_ALIGN_PAD_BYTES;
                let scratch_smem = if use_manual_mma {
                    0
                } else {
                    eff_planes * bq_plane * dv_ext * 4 + TMA_ALIGN_PAD_BYTES
                };
                let one_stage =
                    bkv * d_ext * k_bytes + bkv * dv_ext * v_bytes + TMA_ALIGN_PAD_BYTES;
                let fixed = q_smem + scores_smem + probs_smem + scratch_smem;
                if fixed + 2 * one_stage <= smem_budget {
                    chosen_double = Some((
                        eff_planes,
                        bq_plane,
                        bkv,
                        Pipelining::DOUBLE,
                        fixed + 2 * one_stage,
                    ));
                    break 'mma_search;
                }
                if chosen_single.is_none() && fixed + one_stage <= smem_budget {
                    chosen_single = Some((
                        eff_planes,
                        bq_plane,
                        bkv,
                        Pipelining::SINGLE,
                        fixed + one_stage,
                    ));
                }
            }
        }
        if let Some((eff_planes, bq_plane, bkv, pipelining, shared_bytes)) =
            chosen_double.or(chosen_single)
        {
            let mut builder = Levels::leaf(&[
                (pat.q_dim, mma_m),
                (pat.kv_dim, mma_k),
                (pat.d_dim, d_ext),
                (pat.dv_dim, mma_n),
            ])
            .walk(&[(pat.q_dim, bq_plane / mma_m), (pat.dv_dim, dv_ext / mma_n)])
            .walk(&[(pat.kv_dim, bkv / mma_k)])
            .planes(&[(pat.q_dim, eff_planes)])
            .walk_every(&[pat.kv_dim])
            .cubes(&[pat.q_dim]);
            if !pat.batch_dims.is_empty() {
                builder = builder.batches(&pat.batch_dims);
            }
            let partitioning = Partitioning::new(problem.space.clone(), builder.build());
            let mut widths = StagePreparer::resolve_widths_for_leaf(
                hw,
                problem,
                formats,
                &partitioning,
                value_alignment_ceilings,
            );
            widths[usize::from(pat.out.0)] = 1;
            if let Some(lse) = pat.lse_out {
                widths[usize::from(lse.0)] = 1;
            }
            let config = CubeFlashAttentionMicrokernel::new(
                pat.q_dim,
                pat.kv_dim,
                pat.d_dim,
                pat.dv_dim,
                q_len,
                kv_len,
                bq_plane,
                bkv,
                eff_planes,
                ps,
                pipelining,
                pat.score_expr,
                pat.lse_out.is_some(),
            )
            .with_fast_score(fast_score)
            .with_mode(FlashAttentionMode::Mma {
                mma_m,
                mma_n,
                mma_k,
                use_manual_mma,
            });
            return finalize_streamed_attention(
                hw,
                problem,
                formats,
                pat.q,
                pat.k,
                pat.v,
                pat.out,
                pat.lse_out,
                partitioning,
                widths,
                config,
                plane_size,
                shared_bytes,
                ArithmeticInstruction::Matrix,
            )
            .map(Some);
        }
    }

    // 1c. General SIMT pipelined FlashAttention with causal skipping and multi-row K/V reuse.
    let batch_total: usize = pat
        .batch_dims
        .iter()
        .map(|&d| problem.space.extent(d))
        .product::<usize>()
        .max(1);
    let target_cubes = (hw.properties.hardware.num_streaming_multiprocessors.unwrap_or(16) as usize)
        .max(8);
    let preferred_bq_planes: &[usize] = if batch_total * q_len < target_cubes * 16 {
        &[1, 2, 4]
    } else {
        &[4, 2, 1]
    };
    let max_planes = (plane_count as usize).min(8).min(q_len.max(1)).max(1);
    let mut chosen = None;
    'search: for &bkv in &[64usize, 32, 16] {
        for &bq_plane in preferred_bq_planes {
            let eff_planes = max_planes.min(q_len.div_ceil(bq_plane)).max(1);
            if eff_planes * ps > max_units {
                continue;
            }
            let b_q = bq_plane * eff_planes;
            let q_smem = b_q * d_ext * 4;
            let p_smem = eff_planes * bq_plane * bkv * 4;
            let one_stage = bkv * d_ext * k_bytes + bkv * dv_ext * v_bytes + TMA_ALIGN_PAD_BYTES;
            let double_total = q_smem + p_smem + 2 * one_stage + TMA_ALIGN_PAD_BYTES;
            let single_total = q_smem + p_smem + one_stage + TMA_ALIGN_PAD_BYTES;
            if double_total <= smem_budget {
                chosen = Some((eff_planes, bq_plane, bkv, Pipelining::DOUBLE, double_total));
                break 'search;
            }
            if single_total <= smem_budget {
                chosen = Some((eff_planes, bq_plane, bkv, Pipelining::SINGLE, single_total));
                break 'search;
            }
        }
    }

    let Some((eff_planes, bq_plane, bkv, pipelining, shared_bytes)) = chosen else {
        return Err(Decline::Unserved {
            why: "streamed FlashAttention stage exceeds hardware shared memory budget",
        });
    };

    let mut builder = Levels::leaf(&[
        (pat.q_dim, bq_plane),
        (pat.kv_dim, bkv),
        (pat.d_dim, d_ext),
        (pat.dv_dim, dv_ext),
    ])
    .planes(&[(pat.q_dim, eff_planes)])
    .walk_every(&[pat.kv_dim])
    .cubes(&[pat.q_dim]);
    if !pat.batch_dims.is_empty() {
        builder = builder.batches(&pat.batch_dims);
    }
    let partitioning = Partitioning::new(problem.space.clone(), builder.build());

    let mut widths = StagePreparer::resolve_widths_for_leaf(
        hw,
        problem,
        formats,
        &partitioning,
        value_alignment_ceilings,
    );
    widths[usize::from(pat.out.0)] = 1;
    if let Some(lse) = pat.lse_out {
        widths[usize::from(lse.0)] = 1;
    }

    let config = CubeFlashAttentionMicrokernel::new(
        pat.q_dim,
        pat.kv_dim,
        pat.d_dim,
        pat.dv_dim,
        q_len,
        kv_len,
        bq_plane,
        bkv,
        eff_planes,
        ps,
        pipelining,
        pat.score_expr,
        pat.lse_out.is_some(),
    )
    .with_fast_score(fast_score);
    finalize_streamed_attention(
        hw,
        problem,
        formats,
        pat.q,
        pat.k,
        pat.v,
        pat.out,
        pat.lse_out,
        partitioning,
        widths,
        config,
        plane_size,
        shared_bytes,
        ArithmeticInstruction::Vector,
    )
    .map(Some)
}

#[allow(clippy::too_many_arguments)]
fn finalize_streamed_attention<E: Clone>(
    hw: &Hardware,
    problem: &ProblemComposition<E>,
    formats: &ProblemFormats,
    q: ValueId,
    k: ValueId,
    v: ValueId,
    out: ValueId,
    lse_out: Option<ValueId>,
    partitioning: Partitioning,
    widths: Vec<usize>,
    config: CubeFlashAttentionMicrokernel,
    plane_size: u32,
    shared_bytes: usize,
    instruction: ArithmeticInstruction,
) -> Result<PreparedStage<E>, Decline> {
    let bindings = build_io_or_virtual_bindings(problem, None);
    let composition = MicrokernelComposition::Call(MicrokernelCall::Standard(
        StandardCall::StreamedAttention {
            q,
            k,
            v,
            out,
            lse_out,
            config,
        },
    ));
    let grid = Grid::new(
        hw,
        &partitioning,
        CubeResources {
            plane_width: plane_size,
            shared_memory: shared_bytes,
        },
    )?;
    let mut demand = problem.demand(formats);
    demand.bytes = StagePreparer::actual_traffic_bytes(
        problem,
        formats,
        &partitioning,
        grid.cubes().unwrap_or(1),
    );
    let registers = if instruction == ArithmeticInstruction::Matrix {
        64
    } else {
        32
    };
    let estimate = KernelEstimate {
        cubes: grid.cubes(),
        cube: CubeFootprint {
            units: grid.launch.units_per_cube(),
            shared_memory: shared_bytes,
        },
        demand: Some(demand),
        staging: None,
        work: Some(UnitWork {
            instruction,
            registers,
        }),
    };
    Ok(PreparedStage {
        partitioning,
        widths,
        kernel: KernelPlan {
            bindings,
            composition,
        },
        grid,
        estimate,
    })
}

/// Attempt to prepare a `CubeRoutine` stage as a `K`-walked multi-plane `CubeStaged` GEMM
/// (`Stages::smem_factors` + `Pipelining` + hardware MMA `Tile::accumulator` or software tiled
/// `Tile::register_accumulator`, with optional fused `Map` epilogue).
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_prepare_cube_staged_contract<E: Clone>(
    hw: &Hardware,
    problem: &ProblemComposition<E>,
    formats: &ProblemFormats,
    contract_choice: ContractChoice,
    plane_count: u32,
    plane_size: u32,
    region_extents: &[(Dimension, u32)],
    value_alignment_ceilings: Option<&[usize]>,
) -> Result<Option<PreparedStage<E>>, Decline> {
    let Some(pat) = match_matrix_contract_pattern(problem) else {
        return Ok(None);
    };
    if (0..problem.space.rank()).any(|i| problem.space.extent(problem.space.dimension_at(i)) == 0) {
        return Err(Decline::Unserved {
            why: "zero-extent dimension is not served by CubeStaged contraction",
        });
    }
    if pat.semiring != Semiring::SumProd
        || formats.accum != ElemType::Float(FloatKind::F32)
    {
        return Ok(None);
    }
    let lhs_elem = formats.elem_for_value(problem, pat.lhs);
    let rhs_elem = formats.elem_for_value(problem, pat.rhs);
    let tile_hint = region_extents
        .iter()
        .find(|&&(d, _)| d == pat.m_dim || d == pat.n_dim)
        .map_or(4, |&(_, e)| e);

    match contract_choice {
        ContractChoice::Fragment => prepare_cube_staged_mma(
            hw,
            problem,
            formats,
            &pat,
            lhs_elem,
            rhs_elem,
            plane_count,
            plane_size,
            tile_hint,
            value_alignment_ceilings,
        )
        .map(Some),
        ContractChoice::Shuffle => prepare_cube_staged_software(
            hw,
            problem,
            formats,
            &pat,
            lhs_elem,
            rhs_elem,
            plane_count,
            plane_size,
            tile_hint,
            value_alignment_ceilings,
        )
        .map(Some),
    }
}

/// Attempt to prepare a `PlaneRoutine` stage as a `K`-walked `PlaneShuffle` GEMV
/// (`Levels::units(...).interleaved(K).walk_every(&[K])` + `Tile::register_accumulator` with
/// automatic `plane_sum` across `K`-lanes).
pub(crate) fn try_prepare_plane_shuffle_gemv<E: Clone>(
    hw: &Hardware,
    problem: &ProblemComposition<E>,
    formats: &ProblemFormats,
    plane_size: u32,
    region_extents: &[(Dimension, u32)],
    value_alignment_ceilings: Option<&[usize]>,
) -> Result<Option<PreparedStage<E>>, Decline> {
    let Some(pat) = match_matrix_contract_pattern(problem) else {
        return Ok(None);
    };
    if (0..problem.space.rank()).any(|i| problem.space.extent(problem.space.dimension_at(i)) == 0) {
        return Err(Decline::Unserved {
            why: "zero-extent dimension is not served by PlaneShuffle GEMV",
        });
    }
    // Walked GEMV currently handles pure SumProd f32-accumulated contractions (no fused epilogue).
    if pat.epilogue.is_some()
        || pat.semiring != Semiring::SumProd
        || formats.accum != ElemType::Float(FloatKind::F32)
    {
        return Ok(None);
    }
    let ps = plane_size as usize;
    if !ps.is_power_of_two() || ps == 0 {
        return Ok(None);
    }
    let m_ext = problem.space.extent(pat.m_dim);
    let n_ext = problem.space.extent(pat.n_dim);
    let k_ext = problem.space.extent(pat.k_dim);
    let lhs_elem = formats.elem_for_value(problem, pat.lhs);
    let rhs_elem = formats.elem_for_value(problem, pat.rhs);
    let rhs_is_n_inner = problem.value(pat.rhs).dimensions.last() == Some(&pat.n_dim);
    let rhs_align = value_alignment_ceilings
        .and_then(|t| t.get(usize::from(pat.rhs.0)).copied())
        .unwrap_or_else(|| hw.vector_ceiling(rhs_elem).max(1));
    let out_align = value_alignment_ceilings
        .and_then(|t| t.get(usize::from(pat.prod.0)).copied())
        .unwrap_or_else(|| hw.vector_ceiling(rhs_elem).max(1));

    // When RHS is row-major (`[K, N]`, contiguous along `N`), place consecutive vector lanes along
    // `N` for 128-byte coalesced reads and hold up to 4 rows of `M` in registers so `B` is loaded
    // once per tile. Otherwise (transposed RHS `[N, K]`), vectorize and interleave along `K`.
    let (bm, n_leaf, k_leaf, gn, uk) = if rhs_is_n_inner && rhs_align.min(out_align) >= 2 && ps >= 4
    {
        let tile_hint = region_extents
            .iter()
            .find(|&&(d, _)| d == pat.n_dim)
            .map_or(8, |&(_, e)| e);
        let bm = m_ext.clamp(1, 4);
        let (n_cap, gn_cap) = match tile_hint {
            0..=4 => (4usize, 4usize),
            5..=8 => (4usize, 8usize),
            _ => (2usize, 8usize),
        };
        let max_n_vec = hw
            .vector_ceiling(rhs_elem)
            .min(rhs_align)
            .min(out_align)
            .min(n_cap)
            .max(1);
        let n_leaf = largest_pow2_divisor_walked(n_ext, max_n_vec).max(1);
        let max_gn = (ps / 2).min(gn_cap).max(1);
        let mut gn = max_gn.next_power_of_two().min(max_gn);
        while gn > 1 && !n_ext.is_multiple_of(gn * n_leaf) {
            gn /= 2;
        }
        let uk = (ps / gn).max(1);
        (bm, n_leaf, 1usize, gn, uk)
    } else {
        let gn = if n_ext >= 4 && ps >= 8 {
            4usize
        } else if n_ext >= 2 && ps >= 4 {
            2usize
        } else {
            1usize
        };
        let uk = (ps / gn).max(1);
        let max_k_vec = (16 / lhs_elem.size().max(1)).clamp(1, 8);
        let mut k_leaf = 1usize;
        while k_leaf * 2 <= max_k_vec
            && k_ext.is_multiple_of(k_leaf * 2)
            && k_ext / (k_leaf * 2) >= uk
        {
            k_leaf *= 2;
        }
        (1usize, 1usize, k_leaf, gn, uk)
    };

    let mut builder = Levels::leaf(&[(pat.m_dim, bm), (pat.n_dim, n_leaf), (pat.k_dim, k_leaf)])
        .units(&[(pat.n_dim, gn), (pat.m_dim, 1), (pat.k_dim, uk)])
        .interleaved(pat.k_dim)
        .walk_every(&[pat.k_dim])
        .cubes(&[pat.m_dim, pat.n_dim]);
    if !pat.batch_dims.is_empty() {
        builder = builder.batches(&pat.batch_dims);
    }
    let partitioning = Partitioning::new(problem.space.clone(), builder.build());

    let mut widths = StagePreparer::resolve_widths_for_leaf(
        hw,
        problem,
        formats,
        &partitioning,
        value_alignment_ceilings,
    );
    // Keep `rhs` and `out` widths aligned when `k_leaf == 1` (`Tile::register_accumulator` invariant).
    if k_leaf == 1 {
        let rw = widths[usize::from(pat.rhs.0)];
        let aw = widths[usize::from(pat.prod.0)];
        let matched = rw.min(aw).max(1);
        widths[usize::from(pat.rhs.0)] = matched;
        widths[usize::from(pat.prod.0)] = matched;
    }
    let bindings = build_io_or_virtual_bindings(problem, None);
    let composition = MicrokernelComposition::Call(MicrokernelCall::Standard(
        StandardCall::Contract {
            variant: ContractMicrokernelKind::PlaneShuffleWalked { multi_plane: false },
            semiring: pat.semiring,
            dims: vec![pat.k_dim],
            lhs: pat.lhs,
            rhs: pat.rhs,
            out: pat.prod,
        },
    ));
    let grid = Grid::new(
        hw,
        &partitioning,
        CubeResources {
            plane_width: plane_size,
            shared_memory: 0,
        },
    )?;
    let mut demand = problem.demand(formats);
    demand.bytes = StagePreparer::actual_traffic_bytes(
        problem,
        formats,
        &partitioning,
        grid.cubes().unwrap_or(1),
    );
    let estimate = KernelEstimate {
        cubes: grid.cubes(),
        cube: CubeFootprint {
            units: grid.launch.units_per_cube(),
            shared_memory: 0,
        },
        demand: Some(demand),
        staging: None,
        work: Some(UnitWork {
            instruction: ArithmeticInstruction::Vector,
            registers: 32,
        }),
    };
    Ok(Some(PreparedStage {
        partitioning,
        widths,
        kernel: KernelPlan {
            bindings,
            composition,
        },
        grid,
        estimate,
    }))
}

#[allow(clippy::too_many_arguments)]
fn prepare_cube_staged_mma<E: Clone>(
    hw: &Hardware,
    problem: &ProblemComposition<E>,
    formats: &ProblemFormats,
    pat: &MatrixContractPattern,
    lhs_elem: ElemType,
    rhs_elem: ElemType,
    plane_count: u32,
    plane_size: u32,
    tile_hint: u32,
    value_alignment_ceilings: Option<&[usize]>,
) -> Result<PreparedStage<E>, Decline> {
    if pat.semiring != Semiring::SumProd {
        return Err(Decline::Unserved {
            why: "hardware matrix instructions require SumProd semiring",
        });
    }
    let Some((mma_m, mma_n, mma_k)) = find_hardware_mma(hw, lhs_elem, rhs_elem, formats.accum)
    else {
        return Err(Decline::Unserved {
            why: "no hardware matrix instruction matches operand and accumulator types",
        });
    };

    let (pm, pn) = split_planes_2d(plane_count as usize);
    let (fm, fn_, k_steps) = match tile_hint {
        0 | 1 => (2usize, 2usize, 2usize),
        2..=4 => (4usize, 2usize, 2usize),
        _ => (4usize, 4usize, 2usize),
    };
    let bm = pm * fm * mma_m;
    let bn = pn * fn_ * mma_n;
    let bk = k_steps * mma_k;

    const ALIGN_PAD_BYTES: usize = 256;
    let scratch = Scratch::OneTile;
    let scratch_bytes = (pm * pn) * mma_m * mma_n * formats.accum.size() + ALIGN_PAD_BYTES;
    let epilogue_bytes = if let Some((_, _, out_id)) = &pat.epilogue {
        bm * bn * formats.elem_for_value(problem, *out_id).size() + ALIGN_PAD_BYTES
    } else {
        0
    };
    let one_stage = bm * bk * lhs_elem.size() + bk * bn * rhs_elem.size() + ALIGN_PAD_BYTES;
    let smem_budget = hw.shared_memory_budget();
    let (pipelining, shared_bytes) = if 2 * one_stage + scratch_bytes + epilogue_bytes <= smem_budget
    {
        (
            Pipelining::DOUBLE,
            2 * one_stage + scratch_bytes + epilogue_bytes,
        )
    } else if one_stage + scratch_bytes + epilogue_bytes <= smem_budget {
        (
            Pipelining::SINGLE,
            one_stage + scratch_bytes + epilogue_bytes,
        )
    } else {
        return Err(Decline::Unserved {
            why: "CubeStaged hardware MMA tile exceeds hardware shared memory budget",
        });
    };

    let mut builder = Levels::leaf(&[(pat.m_dim, mma_m), (pat.n_dim, mma_n), (pat.k_dim, mma_k)])
        .walk(&[(pat.m_dim, fm), (pat.n_dim, fn_)])
        .walk(&[(pat.k_dim, k_steps)])
        .planes(&[(pat.m_dim, pm), (pat.n_dim, pn)])
        .walk_every(&[pat.k_dim])
        .cubes(&[pat.m_dim, pat.n_dim]);
    if !pat.batch_dims.is_empty() {
        builder = builder.batches(&pat.batch_dims);
    }
    let partitioning = Partitioning::new(problem.space.clone(), builder.build());

    finalize_cube_staged_stage(
        hw,
        problem,
        formats,
        pat,
        partitioning,
        CubeStagedContractMicrokernel::new(
            pat.semiring,
            pat.k_dim,
            pipelining,
            StageStorage::STRIDED,
            scratch,
            None,
            true,
        ),
        plane_size,
        shared_bytes,
        ArithmeticInstruction::Matrix,
        value_alignment_ceilings,
    )
}

#[allow(clippy::too_many_arguments)]
fn prepare_cube_staged_software<E: Clone>(
    hw: &Hardware,
    problem: &ProblemComposition<E>,
    formats: &ProblemFormats,
    pat: &MatrixContractPattern,
    lhs_elem: ElemType,
    rhs_elem: ElemType,
    plane_count: u32,
    plane_size: u32,
    tile_hint: u32,
    value_alignment_ceilings: Option<&[usize]>,
) -> Result<PreparedStage<E>, Decline> {
    let ps = plane_size as usize;
    let (um, un) = split_units_2d(ps);
    let (pm, pn) = split_planes_2d(plane_count as usize);
    let (mr, nr, bk) = match tile_hint {
        0 | 1 => (2usize, 2usize, 8usize),
        _ => (4usize, 4usize, 8usize),
    };
    let bm = pm * um * mr;
    let bn = pn * un * nr;

    const ALIGN_PAD_BYTES: usize = 256;
    let epilogue_bytes = if let Some((_, _, out_id)) = &pat.epilogue {
        bm * bn * formats.elem_for_value(problem, *out_id).size() + ALIGN_PAD_BYTES
    } else {
        0
    };
    let one_stage = bm * bk * lhs_elem.size() + bk * bn * rhs_elem.size() + ALIGN_PAD_BYTES;
    let smem_budget = hw.shared_memory_budget();
    let (pipelining, shared_bytes) = if 2 * one_stage + epilogue_bytes <= smem_budget {
        (Pipelining::DOUBLE, 2 * one_stage + epilogue_bytes)
    } else if one_stage + epilogue_bytes <= smem_budget {
        (Pipelining::SINGLE, one_stage + epilogue_bytes)
    } else {
        return Err(Decline::Unserved {
            why: "CubeStaged software tile exceeds hardware shared memory budget",
        });
    };

    let mut builder = Levels::leaf(&[(pat.m_dim, mr), (pat.n_dim, nr), (pat.k_dim, 1)])
        .units(&[(pat.m_dim, um), (pat.n_dim, un)])
        .walk(&[(pat.k_dim, bk)])
        .planes(&[(pat.m_dim, pm), (pat.n_dim, pn)])
        .walk_every(&[pat.k_dim])
        .cubes(&[pat.m_dim, pat.n_dim]);
    if !pat.batch_dims.is_empty() {
        builder = builder.batches(&pat.batch_dims);
    }
    let partitioning = Partitioning::new(problem.space.clone(), builder.build());

    finalize_cube_staged_stage(
        hw,
        problem,
        formats,
        pat,
        partitioning,
        CubeStagedContractMicrokernel::new(
            pat.semiring,
            pat.k_dim,
            pipelining,
            StageStorage::STRIDED,
            Scratch::None,
            None,
            false,
        ),
        plane_size,
        shared_bytes,
        ArithmeticInstruction::Vector,
        value_alignment_ceilings,
    )
}

#[allow(clippy::too_many_arguments)]
fn finalize_cube_staged_stage<E: Clone>(
    hw: &Hardware,
    problem: &ProblemComposition<E>,
    formats: &ProblemFormats,
    pat: &MatrixContractPattern,
    partitioning: Partitioning,
    config: CubeStagedContractMicrokernel,
    plane_size: u32,
    shared_bytes: usize,
    instruction: ArithmeticInstruction,
    value_alignment_ceilings: Option<&[usize]>,
) -> Result<PreparedStage<E>, Decline> {
    let mut widths = StagePreparer::resolve_widths_for_leaf(
        hw,
        problem,
        formats,
        &partitioning,
        value_alignment_ceilings,
    );
    // Software `Tile::register_accumulator` with `k_leaf == 1` requires `rhs` and accumulator
    // drain tile vector widths to match (`OutputBox` / `smem_box()` always has vector width 1).
    if !config.use_hardware_mma {
        let rhs_idx = usize::from(pat.rhs.0);
        let prod_idx = usize::from(pat.prod.0);
        if pat.epilogue.is_some() {
            widths[rhs_idx] = 1;
            widths[prod_idx] = 1;
        } else {
            let matched = widths[rhs_idx].min(widths[prod_idx]).max(1);
            widths[rhs_idx] = matched;
            widths[prod_idx] = matched;
        }
    }
    let epilogue_output_box = pat.epilogue.as_ref().and_then(|(_, _, out)| {
        problem
            .outputs
            .iter()
            .position(|&id| id == *out)
            .map(|out_idx| (pat.prod, out_idx))
    });
    let bindings = build_io_or_virtual_bindings(problem, epilogue_output_box);

    let contract_call = MicrokernelComposition::Call(MicrokernelCall::Standard(
        StandardCall::Contract {
            variant: ContractMicrokernelKind::CubeStaged(config),
            semiring: pat.semiring,
            dims: vec![pat.k_dim],
            lhs: pat.lhs,
            rhs: pat.rhs,
            out: pat.prod,
        },
    ));
    let composition = match &pat.epilogue {
        None => contract_call,
        Some((inputs, expr, out)) => MicrokernelComposition::Sequence(vec![
            contract_call,
            MicrokernelComposition::Call(MicrokernelCall::Standard(StandardCall::Map {
                scope: Scope::Cube,
                inputs: inputs.clone(),
                expr: expr.clone(),
                out: *out,
            })),
        ]),
    };

    let grid = Grid::new(
        hw,
        &partitioning,
        CubeResources {
            plane_width: plane_size,
            shared_memory: shared_bytes,
        },
    )?;
    let registers = if instruction == ArithmeticInstruction::Matrix {
        64
    } else {
        32
    };
    let cube_box = partitioning.box_of(cubecl::tile::space::ComputeScope::Cube);
    let bm = cube_box.extent(pat.m_dim).max(1);
    let bn = cube_box.extent(pat.n_dim).max(1);
    let m_fill = problem.space.extent(pat.m_dim).min(bm).max(1);
    let n_fill = problem.space.extent(pat.n_dim).min(bn).max(1);
    let mut demand = problem.demand(formats);
    let raw_bytes = StagePreparer::actual_traffic_bytes(
        problem,
        formats,
        &partitioning,
        grid.cubes().unwrap_or(1),
    );
    // Account for wasted staging & barrier overhead when M is much smaller than the cube tile.
    demand.bytes = if m_fill < bm {
        (raw_bytes as u128 * bm as u128 / m_fill as u128).min(usize::MAX as u128) as usize
    } else {
        raw_bytes
    };
    let estimate = KernelEstimate {
        cubes: grid.cubes(),
        cube: CubeFootprint {
            units: {
                let raw = grid.launch.units_per_cube();
                ((raw as u64) * (m_fill as u64) * (n_fill as u64) / ((bm * bn) as u64)).max(1)
                    as u32
            },
            shared_memory: shared_bytes,
        },
        demand: Some(demand),
        staging: None,
        work: Some(UnitWork {
            instruction,
            registers,
        }),
    };
    Ok(PreparedStage {
        partitioning,
        widths,
        kernel: KernelPlan {
            bindings,
            composition,
        },
        grid,
        estimate,
    })
}

fn find_manual_mma(
    hw: &Hardware,
    lhs_elem: ElemType,
    rhs_elem: ElemType,
    accum_elem: ElemType,
) -> Option<(usize, usize, usize)> {
    hw.properties
        .features
        .matmul
        .mma
        .iter()
        .filter(|cfg| cfg.a_type == lhs_elem && cfg.b_type == rhs_elem && cfg.cd_type == accum_elem)
        .map(|cfg| (cfg.m as usize, cfg.n as usize, cfg.k as usize))
        .max_by_key(|&(m, n, k)| m * n * k)
}

fn find_hardware_mma(
    hw: &Hardware,
    lhs_elem: ElemType,
    rhs_elem: ElemType,
    accum_elem: ElemType,
) -> Option<(usize, usize, usize)> {
    // Prefer larger hardware matrix shapes (`16x16x16` / `16x8x16` over `8x8x8`) for throughput.
    hw.properties
        .features
        .matmul
        .cmma
        .iter()
        .filter(|cfg| cfg.a_type == lhs_elem && cfg.b_type == rhs_elem && cfg.cd_type == accum_elem)
        .map(|cfg| (cfg.m as usize, cfg.n as usize, cfg.k as usize))
        .max_by_key(|&(m, n, k)| m * n * k)
}

fn split_planes_2d(plane_count: usize) -> (usize, usize) {
    match plane_count {
        0 | 1 => (1, 1),
        2 => (1, 2),
        4 => (2, 2),
        8 => (2, 4),
        n => {
            let mut pm = 1usize;
            while pm * pm * 2 <= n && n.is_multiple_of(pm * 2) {
                pm *= 2;
            }
            (pm, n / pm)
        }
    }
}

fn split_units_2d(plane_size: usize) -> (usize, usize) {
    match plane_size {
        64 => (8, 8),
        32 => (4, 8),
        16 => (4, 4),
        8 => (2, 4),
        n => (1, n.max(1)),
    }
}

fn build_io_or_virtual_bindings<E>(
    problem: &ProblemComposition<E>,
    epilogue_output_box: Option<(ValueId, usize)>,
) -> Vec<TileBinding> {
    (0..problem.values.len())
        .map(|idx| {
            let vid = ValueId(idx as u16);
            if let Some(pos) = problem.inputs.iter().position(|&id| id == vid) {
                return TileBinding::Input(pos);
            }
            if let Some(pos) = problem.outputs.iter().position(|&id| id == vid) {
                return TileBinding::Output(pos);
            }
            if let Some((mid, out_idx)) = epilogue_output_box
                && mid == vid
            {
                return TileBinding::OutputBox(out_idx);
            }
            TileBinding::Virtual
        })
        .collect()
}

fn match_matrix_contract_pattern<E>(
    problem: &ProblemComposition<E>,
) -> Option<MatrixContractPattern> {
    let (contract_node, epilogue_node) = match problem.nodes.as_slice() {
        [c] => (c, None),
        [c, m] => (c, Some(m)),
        _ => return None,
    };
    let ProblemNode::Contract {
        semiring,
        dims,
        lhs,
        rhs,
        out: prod,
    } = contract_node
    else {
        return None;
    };
    if dims.len() != 1 || !problem.is_input(*lhs) || !problem.is_input(*rhs) {
        return None;
    }
    let k_dim = dims[0];
    let lhs_dims = &problem.value(*lhs).dimensions;
    let rhs_dims = &problem.value(*rhs).dimensions;
    let out_dims = &problem.value(*prod).dimensions;
    if out_dims.len() < 2 {
        return None;
    }
    let batch_len = out_dims.len() - 2;
    let batch_dims = out_dims[..batch_len].to_vec();
    let m_dim = out_dims[batch_len];
    let n_dim = out_dims[batch_len + 1];

    // Verify `lhs` has leading `batch_dims` + `{m, k}`, and `rhs` has either leading `batch_dims`
    // + `{k, n}` or unbatched broadcast `{k, n}`.
    let lhs_valid = lhs_dims.len() == batch_len + 2
        && lhs_dims[..batch_len] == batch_dims[..]
        && lhs_dims[batch_len..].contains(&m_dim)
        && lhs_dims[batch_len..].contains(&k_dim);
    let rhs_batched = rhs_dims.len() == batch_len + 2
        && rhs_dims[..batch_len] == batch_dims[..]
        && rhs_dims[batch_len..].contains(&n_dim)
        && rhs_dims[batch_len..].contains(&k_dim);
    let rhs_broadcast = rhs_dims.len() == 2
        && rhs_dims.contains(&n_dim)
        && rhs_dims.contains(&k_dim);
    if !lhs_valid || !(rhs_batched || rhs_broadcast) {
        return None;
    }

    let epilogue = match epilogue_node {
        None => None,
        Some(ProblemNode::Map { inputs, expr, out }) => {
            if problem.is_output(*prod)
                || !problem.is_output(*out)
                || !inputs.contains(prod)
                || expr
                    .nodes
                    .iter()
                    .any(|n| matches!(n, ExprNode::Restrict { .. }))
            {
                return None;
            }
            if !problem.value(*out).same_dimensions(problem.value(*prod)) {
                return None;
            }
            Some((inputs.clone(), expr.clone(), *out))
        }
        Some(_) => return None,
    };

    Some(MatrixContractPattern {
        batch_dims,
        m_dim,
        n_dim,
        k_dim,
        semiring: *semiring,
        lhs: *lhs,
        rhs: *rhs,
        prod: *prod,
        epilogue,
    })
}

fn match_attention_pattern<E>(problem: &ProblemComposition<E>) -> Option<AttentionPattern> {
    // Pattern A (coupled inference): [Contract(Q, K -> raw), (opt Map(raw -> scores)), Reduce(OnlineSoftmaxProduct, [KV], scores, aux=V -> out)]
    // Pattern B (training with LSE): [Contract(Q, K -> raw), (opt Map(raw -> scores)), Reduce(OnlineSoftmax, [KV], scores -> lse), Map([scores, lse], safe_exp_sub -> probs), Contract([KV], probs, V -> out)]
    let nodes = &problem.nodes;
    if nodes.len() < 2 || nodes.len() > 5 {
        return None;
    }

    let ProblemNode::Contract {
        semiring: Semiring::SumProd,
        dims: qk_dims,
        lhs: q,
        rhs: k,
        out: raw,
    } = &nodes[0]
    else {
        return None;
    };
    if qk_dims.len() != 1 || !problem.is_input(*q) || !problem.is_input(*k) || problem.is_output(*raw)
    {
        return None;
    }
    let d_dim = qk_dims[0];

    let (scores_vid, score_expr, next_idx) = match nodes.get(1) {
        Some(ProblemNode::Map { inputs, expr, out })
            if inputs.as_slice() == [*raw]
                && !problem.is_output(*out)
                && !expr.restricts_input(ExprInput(0)) =>
        {
            (*out, Some(expr.clone()), 2usize)
        }
        _ => (*raw, None, 1usize),
    };

    let (kv_dim, v, out, lse_out) = match &nodes[next_idx..] {
        [
            ProblemNode::Reduce {
                algebra: ReductionAlgebra::OnlineSoftmaxProduct,
                dims: kv_dims,
                input,
                auxiliary: Some(v_id),
                out: out_id,
            },
        ] if kv_dims.len() == 1 && *input == scores_vid && problem.is_input(*v_id) => {
            (kv_dims[0], *v_id, *out_id, None)
        }
        [
            ProblemNode::Reduce {
                algebra: ReductionAlgebra::OnlineSoftmax,
                dims: kv_dims,
                input,
                auxiliary: None,
                out: lse_id,
            },
            ProblemNode::Map {
                inputs: prob_inputs,
                expr: prob_expr,
                out: probs_id,
            },
            ProblemNode::Contract {
                semiring: Semiring::SumProd,
                dims: pv_dims,
                lhs: p_lhs,
                rhs: p_rhs,
                out: out_id,
            },
        ] if kv_dims.len() == 1
            && *input == scores_vid
            && !problem.is_output(*probs_id)
            && is_softmax_prob_expr(prob_inputs, prob_expr, scores_vid, *lse_id)
            && pv_dims == kv_dims
            && (*p_lhs == *probs_id || *p_rhs == *probs_id) =>
        {
            let v_id = if *p_lhs == *probs_id { *p_rhs } else { *p_lhs };
            if !problem.is_input(v_id) {
                return None;
            }
            let lse_opt = problem.is_output(*lse_id).then_some(*lse_id);
            (kv_dims[0], v_id, *out_id, lse_opt)
        }
        _ => return None,
    };

    // Validate tensor dimension conventions: Q=[B.., Q, D], K=[B_k.., KV, D], V=[B_v.., KV, DV], Out=[B.., Q, DV].
    let q_dims = &problem.value(*q).dimensions;
    let k_dims = &problem.value(*k).dimensions;
    let v_dims = &problem.value(v).dimensions;
    let out_dims = &problem.value(out).dimensions;
    if q_dims.len() < 2 || k_dims.len() < 2 || v_dims.len() < 2 || out_dims.len() < 2 {
        return None;
    }
    if *q_dims.last()? != d_dim || *k_dims.last()? != d_dim {
        return None;
    }
    let q_dim = q_dims[q_dims.len() - 2];
    if k_dims[k_dims.len() - 2] != kv_dim || v_dims[v_dims.len() - 2] != kv_dim {
        return None;
    }
    let dv_dim = *v_dims.last()?;
    if out_dims[out_dims.len() - 2] != q_dim || *out_dims.last()? != dv_dim {
        return None;
    }
    if let Some(lse) = lse_out
        && *problem.value(lse).dimensions.last()? != q_dim
    {
        return None;
    }
    let batch_dims = out_dims[..out_dims.len() - 2].to_vec();
    // Ensure K and V batch dims are subsets of out's batch dims (supports MHA, MQA, and GQA!).
    if !k_dims[..k_dims.len() - 2]
        .iter()
        .all(|d| batch_dims.contains(d))
        || !v_dims[..v_dims.len() - 2]
            .iter()
            .all(|d| batch_dims.contains(d))
    {
        return None;
    }

    Some(AttentionPattern {
        batch_dims,
        q_dim,
        kv_dim,
        d_dim,
        dv_dim,
        q: *q,
        k: *k,
        v,
        out,
        lse_out,
        score_expr,
    })
}

fn is_softmax_prob_expr(
    inputs: &[ValueId],
    expr: &ExprTree,
    scores: ValueId,
    lse: ValueId,
) -> bool {
    if inputs.len() != 2 {
        return false;
    }
    let is_exp_sub = |nid: cubek_std::expr::ExprId| {
        let Some(ExprNode::Unary {
            op: UnaryOp::Exp,
            operand,
        }) = expr.nodes.get(usize::from(nid.0))
        else {
            return false;
        };
        let Some(ExprNode::Binary {
            op: BinaryOp::Sub,
            lhs,
            rhs,
        }) = expr.nodes.get(usize::from(operand.0))
        else {
            return false;
        };
        matches!(
            (
                expr.nodes.get(usize::from(lhs.0)),
                expr.nodes.get(usize::from(rhs.0))
            ),
            (
                Some(ExprNode::Input(ExprInput(a))),
                Some(ExprNode::Input(ExprInput(b)))
            ) if inputs.get(usize::from(*a)) == Some(&scores)
                && inputs.get(usize::from(*b)) == Some(&lse)
        )
    };
    if is_exp_sub(expr.root) {
        return true;
    }
    let Some(ExprNode::Select {
        cond,
        then_val,
        else_val,
    }) = expr.nodes.get(usize::from(expr.root.0))
    else {
        return false;
    };
    let cond_ok = matches!(
        expr.nodes.get(usize::from(cond.0)),
        Some(ExprNode::Binary {
            op: BinaryOp::Gt,
            lhs,
            rhs,
        }) if matches!(
            (
                expr.nodes.get(usize::from(lhs.0)),
                expr.nodes.get(usize::from(rhs.0))
            ),
            (
                Some(ExprNode::Input(ExprInput(a))),
                Some(ExprNode::ConstantBits(b))
            ) if inputs.get(usize::from(*a)) == Some(&scores)
                && f32::from_bits(*b) == f32::NEG_INFINITY
        )
    );
    cond_ok
        && is_exp_sub(*then_val)
        && matches!(
            expr.nodes.get(usize::from(else_val.0)),
            Some(ExprNode::ConstantBits(b)) if f32::from_bits(*b) == 0.0
        )
}

fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a.max(1)
}

fn lcm_usize(a: usize, b: usize) -> usize {
    (a / gcd_usize(a, b)).saturating_mul(b)
}

fn largest_pow2_divisor_walked(extent: usize, ceiling: usize) -> usize {
    let mut w = ceiling.max(1).next_power_of_two();
    while w > ceiling {
        w /= 2;
    }
    while w > 1 && !extent.is_multiple_of(w) {
        w /= 2;
    }
    w.max(1)
}

fn match_scaled_input(expr: &ExprTree, id: cubek_std::expr::ExprId) -> Option<u32> {
    match expr.nodes.get(usize::from(id.0))? {
        ExprNode::Input(ExprInput(0)) => Some(1.0f32.to_bits()),
        ExprNode::Binary {
            op: BinaryOp::Mul,
            lhs,
            rhs,
        } => match (
            expr.nodes.get(usize::from(lhs.0)),
            expr.nodes.get(usize::from(rhs.0)),
        ) {
            (Some(ExprNode::Input(ExprInput(0))), Some(ExprNode::ConstantBits(b)))
            | (Some(ExprNode::ConstantBits(b)), Some(ExprNode::Input(ExprInput(0)))) => Some(*b),
            _ => None,
        },
        _ => None,
    }
}

fn match_causal_cond(
    expr: &ExprTree,
    cond: cubek_std::expr::ExprId,
    q_dim: Dimension,
    kv_dim: Dimension,
) -> Option<i32> {
    let ExprNode::Binary {
        op: BinaryOp::Le,
        lhs,
        rhs,
    } = expr.nodes.get(usize::from(cond.0))?
    else {
        return None;
    };
    if !matches!(expr.nodes.get(usize::from(lhs.0)), Some(ExprNode::Coord(d)) if *d == kv_dim) {
        return None;
    }
    match expr.nodes.get(usize::from(rhs.0))? {
        ExprNode::Coord(d) if *d == q_dim => Some(0),
        ExprNode::Binary {
            op: BinaryOp::Add,
            lhs: a,
            rhs: b,
        } => {
            let bits = match (
                expr.nodes.get(usize::from(a.0)),
                expr.nodes.get(usize::from(b.0)),
            ) {
                (Some(ExprNode::Coord(d)), Some(ExprNode::ConstantBits(bits)))
                | (Some(ExprNode::ConstantBits(bits)), Some(ExprNode::Coord(d)))
                    if *d == q_dim =>
                {
                    *bits
                }
                _ => return None,
            };
            let off = f32::from_bits(bits);
            if off.is_finite()
                && off.fract() == 0.0
                && off >= (i32::MIN as f32)
                && off <= (i32::MAX as f32)
            {
                Some(off as i32)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn extract_fast_score(
    score_expr: Option<&ExprTree>,
    q_dim: Dimension,
    kv_dim: Dimension,
) -> AttentionFastScore {
    let Some(expr) = score_expr else {
        return AttentionFastScore::Scaled {
            scale_bits: 1.0f32.to_bits(),
            causal_offset: None,
        };
    };
    if let Some(scale_bits) = match_scaled_input(expr, expr.root) {
        return AttentionFastScore::Scaled {
            scale_bits,
            causal_offset: None,
        };
    }
    if let Some(ExprNode::Select {
        cond,
        then_val,
        else_val,
    }) = expr.nodes.get(usize::from(expr.root.0))
        && matches!(
            expr.nodes.get(usize::from(else_val.0)),
            Some(ExprNode::ConstantBits(b)) if f32::from_bits(*b) == f32::NEG_INFINITY
        )
        && let Some(offset) = match_causal_cond(expr, *cond, q_dim, kv_dim)
        && let Some(scale_bits) = match_scaled_input(expr, *then_val)
    {
        return AttentionFastScore::Scaled {
            scale_bits,
            causal_offset: Some(offset),
        };
    }
    AttentionFastScore::General
}
