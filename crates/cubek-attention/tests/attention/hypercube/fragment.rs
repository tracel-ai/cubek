//! The hypercube of plane fragments: each box's keys cut across its cubes, the split-keys merge
//! launched after it merging the partials they leave.

use core::num::NonZeroUsize;
use cubecl::ir::FloatKind;
use cubek_attention::{AttentionKernel, AttentionRoutineSettings, QueryOrder};
use cubek_microkernel::dual_contract::plane::LhsHolder;
use cubek_std::band::BandVisibility as AttentionVisibility;
use cubek_std::microkernel::StageLayout;
use cubek_test_utils::ScopeChecker;

use crate::attention::{
    AttentionCase, DECODE, DECODE_WIDE, DECODE_WINDOWED_LONG, DECODE_WINDOWED_LONG_PAGED,
    DECODE_WINDOWED_TINY_LONG, DECODES, DECODES_WIDE_FP8, DECODES_WIDE_PAGED,
    DECODES_WIDE_PAGED_DISTANCE, Forward, LOOKAHEAD_OVER_UNEQUAL_RUNS, LOOKAHEADS,
    PROMPT_PAGED_F32, PROMPT_SUNK_FP8, PROMPT_WIDE, PROMPT_WINDOWED_FIRST_LONG,
    PROMPT_WINDOWED_LONG, PROMPTS, PROMPTS_DISTANCE, PROMPTS_WIDE_FP8, PROMPTS_WIDE_PAGED_FP8,
    PROMPTS_WIDE_PER_TENSOR, PROMPTS_WINDOWED_LONG_DISTANCE, VERIFY_DISTANCE, VERIFY_HEAD_DIM_256,
    VERIFY_HEAD_DIM_256_FP8,
};

/// The routine's lead, merged, on every prompt case.
#[test]
fn the_hypercube_fragment_routine_matches_the_host() {
    let forward = Forward::new(AttentionKernel::HypercubeFragmentPartial);
    forward.check(forward.at_its_lead(&PROMPTS));
}

/// Every setting the routine lists at a model's head dim: the stages each cube hands on to the
/// partial it leaves are each a different kernel.
#[test]
fn every_hypercube_fragment_setting_matches_the_host_at_a_head_dim_of_128() {
    let forward = Forward::new(AttentionKernel::HypercubeFragmentPartial);
    forward.check(forward.at_every_setting(&[PROMPT_WIDE]));
}

/// Every microkernel setting the routine lists, on eight cubes a box, over every FP8 cache at a
/// model's head dim: `e4m3` keys multiplied on the device's FP8 instruction, the query converted
/// ahead, or keys widened to the query's `f16` by their stage; `e4m3` values multiplied on it
/// beside the probabilities cast to `e4m3`, or widened to the query's `f16` by theirs.
/// The cubes a box splits over change the merge, not the score, so one count stands for them.
#[test]
fn every_hypercube_fragment_microkernel_reads_every_fp8_cache() {
    let forward = Forward::new(AttentionKernel::HypercubeFragmentPartial);
    let eight_cubes = forward.settings().into_iter().filter(|settings| {
        matches!(settings, AttentionRoutineSettings::HypercubeFragmentPartial(settings)
                if settings.cubes_along_keys.get() == 8)
    });
    forward.check(forward.at(eight_cubes, &PROMPTS_WIDE_FP8));
}

/// Every microkernel setting the routine lists, on eight cubes a box, over an `e4m3` cache whose
/// first key draws every query's score far above the others', as a model's attention sink does:
/// the cube holding it hands the merge a max kept below its scores and a sum under the
/// probabilities' scale, which merge as any other pair.
#[test]
fn every_hypercube_fragment_microkernel_keeps_the_weight_beside_an_fp8_sink() {
    let forward = Forward::new(AttentionKernel::HypercubeFragmentPartial);
    let eight_cubes = forward.settings().into_iter().filter(|settings| {
        matches!(settings, AttentionRoutineSettings::HypercubeFragmentPartial(settings)
                if settings.cubes_along_keys.get() == 8)
    });
    forward.check(forward.at(eight_cubes, &[PROMPT_SUNK_FP8]));
}

/// Every microkernel setting the routine lists, on eight cubes a box, over a cache quantized per
/// tensor at a model's head dim: each cube's partial output leaves under the values' scale, its
/// max and sum under none, so the merge reads them as any other.
#[test]
fn every_hypercube_fragment_microkernel_reads_a_cache_quantized_per_tensor() {
    let forward = Forward::new(AttentionKernel::HypercubeFragmentPartial);
    let eight_cubes = forward.settings().into_iter().filter(|settings| {
        matches!(settings, AttentionRoutineSettings::HypercubeFragmentPartial(settings)
                if settings.cubes_along_keys.get() == 8)
    });
    forward.check(forward.at(eight_cubes, &PROMPTS_WIDE_PER_TENSOR));
}

/// The routine's lead under a distance bias, its keys split across cubes and merged: each cube's
/// partial holds the bias of its own keys.
#[test]
fn the_hypercube_fragment_routine_adds_a_distance_bias() {
    let forward = Forward::new(AttentionKernel::HypercubeFragmentPartial);
    forward.check(forward.at_its_lead(&PROMPTS_DISTANCE));
    forward.check(forward.at_its_lead(&PROMPTS_WINDOWED_LONG_DISTANCE));
}

/// Multi-head small-q verification (`f16` KV) at head dim 256 across all six GQA heads.
#[test]
fn multi_head_hypercube_fragment_matches_the_host_at_head_dim_256() {
    let forward = Forward::new(AttentionKernel::HypercubeFragmentPartial);
    let multi_head = forward.settings().into_iter().filter(|settings| {
        matches!(
            settings,
            AttentionRoutineSettings::HypercubeFragmentPartial(settings)
                if settings.cubes_along_keys.get() == 8 && settings.microkernel.cube.heads.get() > 1
        )
    });
    forward.check(forward.at(multi_head, &[VERIFY_HEAD_DIM_256]));
}

/// Multi-head small-q verification (`e4m3` KV) at head dim 256 across all six GQA heads.
#[test]
fn multi_head_hypercube_fragment_reads_fp8_cache_at_head_dim_256() {
    let forward = Forward::new(AttentionKernel::HypercubeFragmentPartial);
    let multi_head = forward.settings().into_iter().filter(|settings| {
        matches!(
            settings,
            AttentionRoutineSettings::HypercubeFragmentPartial(settings)
                if settings.cubes_along_keys.get() == 8 && settings.microkernel.cube.heads.get() > 1
        )
    });
    forward.check(forward.at(multi_head, &[VERIFY_HEAD_DIM_256_FP8]));
}

/// The routine over long sliding-window cases (including non-power-of-two cube counts): active
/// cubes start at the window's first step and remap slots densely.
#[test]
fn hypercube_fragment_windowed_long_matches_the_host() {
    let forward = Forward::new(AttentionKernel::HypercubeFragmentPartial);
    let settings = forward.settings();
    let fragment = |count: usize| {
        settings
            .iter()
            .filter(move |settings| {
                matches!(
                    settings,
                    AttentionRoutineSettings::HypercubeFragmentPartial(settings)
                        if settings.cubes_along_keys.get() == count
                            && settings.microkernel == cubek_microkernel::dual_contract::hypercube::HypercubeStagedDualContractMicrokernelSettings::DEFAULT
                )
            })
            .cloned()
    };
    forward.check(forward.at(fragment(7).chain(fragment(8)), &[PROMPT_WINDOWED_LONG]));
    forward.check(forward.at(
        fragment(7),
        &[DECODE_WINDOWED_LONG, PROMPT_WINDOWED_FIRST_LONG],
    ));
}

/// Multi-head boxes under a distance bias: the heads share their keys and values, never a row of
/// the table.
#[test]
fn multi_head_hypercube_fragment_adds_a_distance_bias() {
    let forward = Forward::new(AttentionKernel::HypercubeFragmentPartial);
    let multi_head = forward.settings().into_iter().filter(|settings| {
        matches!(
            settings,
            AttentionRoutineSettings::HypercubeFragmentPartial(settings)
                if settings.cubes_along_keys.get() == 8 && settings.microkernel.cube.heads.get() > 1
        )
    });
    forward.check(forward.at(multi_head, &[VERIFY_DISTANCE]));
}

/// Every microkernel setting on eight cubes a box over paged FP8 caches (prefill and single-query
/// decode, `f16` and `bf16` queries, per-tensor scales) and a paged `f32` cache.
#[test]
fn every_hypercube_fragment_microkernel_reads_every_paged_fp8_cache() {
    let forward = Forward::new(AttentionKernel::HypercubeFragmentPartial);
    let eight_cubes = forward.settings().into_iter().filter(|settings| {
        matches!(settings, AttentionRoutineSettings::HypercubeFragmentPartial(settings)
                if settings.cubes_along_keys.get() == 8)
    });
    forward.check(forward.at(eight_cubes, &PROMPTS_WIDE_PAGED_FP8));
    forward.check(forward.at_its_lead(&DECODES_WIDE_PAGED));
    forward.check(forward.at_its_lead(&[PROMPT_PAGED_F32]));
}

/// The last-arrival fragment routine's lead on decode cases, including windowed, paged, FP8,
/// distance-biased, and workspace-reusing launches.
#[test]
fn the_hypercube_last_arrival_fragment_routine_matches_the_host() {
    let forward = Forward::new(AttentionKernel::HypercubeLastArrivalFragment);
    forward.check(forward.at_its_lead(&DECODES));
    forward.check(forward.at_its_lead(&DECODES_WIDE_FP8));
    forward.check(forward.at_its_lead(&[
        DECODE_WINDOWED_LONG,
        DECODE_WINDOWED_LONG_PAGED,
        DECODE_WINDOWED_TINY_LONG,
    ]));
    forward.check(forward.at_its_lead(&DECODES_WIDE_PAGED_DISTANCE));

    let reused = Forward::on_one_workspace(AttentionKernel::HypercubeLastArrivalFragment, 2);
    reused.check(reused.at_its_lead(&[DECODE]));
}

/// Paged FP8 KV decode (`seq_q = 1`, `8:2` GQA, `head_dim = 128`, `page_size = 64`) over both
/// uniform and heavily skewed `attended` lengths (`[13, 135, 384, 589]`, covering single-cube fast
/// paths, partial splits, exact page boundaries, and multi-turn tails), across an orthogonal matrix
/// of `(seq_kv, heads, planes_along_values)` including `(8, 4, 2)` and compact `(4, 4, 2)`
/// double-buffered boxes, non-power-of-two `splits ∈ {2, 3, 6, 8, 12}`, single-cube `CubeStaged`,
/// `HypercubeFragmentPartial`, and two consecutive `HypercubeLastArrivalFragment` launches reusing
/// one workspace.
#[test]
fn hypercube_fragment_wide_multiwarp_and_last_arrival_match_host() {
    const SKEWED_LENGTHS: [usize; 4] = [13, 135, 384, 589];
    const UNIFORM_PAGED_FP8: AttentionCase = AttentionCase {
        batch: 1,
        heads: 8,
        kv_heads: 2,
        seq_q: 1,
        seq_kv: 256,
        head_dim: 128,
        val_dim: 128,
        visibility: AttentionVisibility::All,
        keys: FloatKind::E4M3,
        values: FloatKind::E4M3,
        page_size: NonZeroUsize::new(64),
        lengths: None,
        ..DECODE_WIDE
    };
    const SKEWED_PAGED_FP8: AttentionCase = AttentionCase {
        batch: 4,
        seq_kv: 640,
        lengths: Some(&SKEWED_LENGTHS),
        ..UNIFORM_PAGED_FP8
    };
    let is_decode_cube =
        |cube: &cubek_microkernel::dual_contract::cube::CubeStagedDualContractMicrokernelSettings| {
            cube.plane.query == LhsHolder::Registers
                && cube.plane.seq_q.get() == 1
                && matches!(cube.plane.seq_kv.get(), 4 | 8)
                && cube.planes_along_queries.get() == 1
                && cube.layout == StageLayout::SwizzledBlocks
        };

    // Orthogonal `HypercubeLastArrivalFragment` matrix: `(seq_kv, heads, pv, stages, splits)`.
    let last_arrival_matrix: [(usize, usize, usize, usize, usize); 11] = [
        (8, 1, 1, 1, 4),
        (8, 1, 2, 1, 4),
        (8, 1, 4, 1, 4),
        (8, 1, 2, 2, 2),
        (8, 4, 1, 1, 4),
        (8, 4, 2, 1, 2),
        (8, 4, 2, 1, 3),
        (8, 4, 2, 1, 6),
        (8, 4, 2, 1, 8),
        (8, 4, 2, 2, 3),
        (4, 4, 2, 2, 12),
    ];
    let last_arrival = Forward::new(AttentionKernel::HypercubeLastArrivalFragment);
    let last_arrival_settings: Vec<_> = last_arrival
        .settings()
        .into_iter()
        .filter(|settings| {
            matches!(
                settings,
                AttentionRoutineSettings::HypercubeLastArrivalFragment(settings)
                    if is_decode_cube(&settings.microkernel.cube)
                        && last_arrival_matrix.contains(&(
                            settings.microkernel.cube.plane.seq_kv.get(),
                            settings.microkernel.cube.heads.get(),
                            settings.microkernel.cube.planes_along_values.get(),
                            settings.microkernel.cube.pipelining.in_flight_stage_count.get(),
                            settings.cubes_along_keys.get(),
                        ))
            )
        })
        .collect();
    last_arrival.check(last_arrival.at(last_arrival_settings.iter().copied(), &[SKEWED_PAGED_FP8]));
    let uniform_last_arrival = last_arrival_settings.iter().copied().filter(|settings| {
        matches!(
            settings,
            AttentionRoutineSettings::HypercubeLastArrivalFragment(settings)
                if settings.microkernel.cube.plane.seq_kv.get() == 8
                    && settings.microkernel.cube.heads.get() == 4
                    && settings.microkernel.cube.planes_along_values.get() == 2
                    && settings.microkernel.cube.pipelining.in_flight_stage_count.get() == 1
                    && settings.cubes_along_keys.get() == 3
        )
    });
    last_arrival.check(last_arrival.at(uniform_last_arrival, &[UNIFORM_PAGED_FP8]));

    // Single-cube direct decode path (`CubeStaged`, zero workspace / zero arrival atomics),
    // covering both `(1, 8)` single-buffered and `(1, 4)` double-buffered boxes.
    let staged = Forward::new(AttentionKernel::CubeStaged);
    let staged_settings = staged.settings().into_iter().filter(|settings| {
        matches!(
            settings,
            AttentionRoutineSettings::CubeStaged(settings)
                if settings.queries == QueryOrder::LastFirst
                    && settings.microkernel.is_decode_held_query()
                    && settings.microkernel.heads.get() == 4
                    && settings.microkernel.planes_along_values.get() == 2
                    && matches!(
                        (
                            settings.microkernel.plane.seq_kv.get(),
                            settings.microkernel.pipelining.in_flight_stage_count.get(),
                        ),
                        (8, 1) | (4, 2)
                    )
        )
    });
    staged.check(staged.at(staged_settings, &[UNIFORM_PAGED_FP8, SKEWED_PAGED_FP8]));

    // `HypercubeFragmentPartial` sanity check on `(heads=4, pv=2)` at `splits=3`.
    let partial = Forward::new(AttentionKernel::HypercubeFragmentPartial);
    let partial_settings = partial.settings().into_iter().filter(|settings| {
        matches!(
            settings,
            AttentionRoutineSettings::HypercubeFragmentPartial(settings)
                if is_decode_cube(&settings.microkernel.cube)
                    && settings.microkernel.cube.plane.seq_kv.get() == 8
                    && settings.microkernel.cube.heads.get() == 4
                    && settings.microkernel.cube.planes_along_values.get() == 2
                    && settings.microkernel.cube.pipelining.in_flight_stage_count.get() == 1
                    && settings.cubes_along_keys.get() == 3
        )
    });
    partial.check(partial.at(partial_settings, &[SKEWED_PAGED_FP8]));

    // Two consecutive launches reusing one workspace confirm zero arrival-counter drift across
    // skewed batches (single-cube direct writes and multi-cube last arrivals).
    let reused = Forward::on_one_workspace(AttentionKernel::HypercubeLastArrivalFragment, 2);
    let reused_settings = last_arrival_settings.into_iter().filter(|settings| {
        matches!(
            settings,
            AttentionRoutineSettings::HypercubeLastArrivalFragment(settings)
                if settings.microkernel.cube.plane.seq_kv.get() == 8
                    && settings.microkernel.cube.heads.get() == 4
                    && settings.microkernel.cube.planes_along_values.get() == 2
                    && settings.microkernel.cube.pipelining.in_flight_stage_count.get() == 1
                    && settings.cubes_along_keys.get() == 6
        )
    });
    reused.check(reused.at(reused_settings, &[SKEWED_PAGED_FP8]));
}

/// The routine's lead under a lookahead, at the edges of its boxes.
#[test]
fn the_hypercube_fragment_routine_sees_its_lookahead() {
    let forward = Forward::new(AttentionKernel::HypercubeFragmentPartial);
    forward.check(forward.at_its_lead(&LOOKAHEADS));
}

/// The routine's lead under a lookahead, at the edges of its boxes.
#[test]
fn the_last_arrival_fragment_routine_sees_its_lookahead() {
    let forward = Forward::new(AttentionKernel::HypercubeLastArrivalFragment);
    forward.check(forward.at_its_lead(&LOOKAHEADS));
}

/// The last-arrival fragment routine packs unequal end-to-end runs under a non-zero lookahead.
#[test]
fn the_last_arrival_fragment_routine_packs_unequal_runs_under_a_lookahead() {
    let forward = Forward::new(AttentionKernel::HypercubeLastArrivalFragment);
    forward.check(forward.at_its_lead(&[LOOKAHEAD_OVER_UNEQUAL_RUNS]));
}

/// Multi-query causal paged FP8 KV attention (`seq_q = 64`, `seq_kv = 193`, `8:2` GQA,
/// `head_dim = 64`, `page_size = 64`) matches the host for the single-buffered `(2, 2)` and
/// `(2, 4)` register-held-query swizzled boxes (plus the `(2, 2, 4, 1)` stage-held-query box)
/// under `CubeStaged` and the register-held-query boxes under `HypercubeLastArrivalFragment`
/// (including consecutive launches reusing one workspace).
#[test]
fn multi_query_last_arrival_and_single_buffered_held_query_match_host() {
    const CAUSAL_PAGED_FP8_D64: AttentionCase = AttentionCase {
        batch: 1,
        heads: 8,
        kv_heads: 2,
        seq_q: 64,
        seq_kv: 193,
        head_dim: 64,
        val_dim: 64,
        visibility: AttentionVisibility::Causal {
            anchor: cubek_std::band::BandAnchor::Last,
        },
        keys: FloatKind::E4M3,
        values: FloatKind::E4M3,
        page_size: NonZeroUsize::new(64),
        lengths: None,
        ..DECODE_WIDE
    };
    let is_multi_query_held =
        |cube: &cubek_microkernel::dual_contract::cube::CubeStagedDualContractMicrokernelSettings| {
            cube.plane.query == LhsHolder::Registers
                && cube.plane.seq_q.get() == 2
                && matches!(cube.plane.seq_kv.get(), 2 | 4)
                && cube.pipelining.in_flight_stage_count.get() == 1
                && cube.layout == StageLayout::SwizzledBlocks
                && matches!(
                    (cube.heads.get(), cube.planes_along_queries.get()),
                    (4, 1) | (2, 2)
                )
        };
    let is_stage_held_two_by_two =
        |cube: &cubek_microkernel::dual_contract::cube::CubeStagedDualContractMicrokernelSettings| {
            cube.plane.query == LhsHolder::Stage
                && cube.plane.seq_q.get() == 2
                && cube.plane.seq_kv.get() == 2
                && cube.pipelining.in_flight_stage_count.get() == 1
                && cube.layout == StageLayout::SwizzledBlocks
                && cube.heads.get() == 4
                && cube.planes_along_queries.get() == 1
        };

    let staged = Forward::new(AttentionKernel::CubeStaged);
    let staged_settings: Vec<_> = staged
        .settings()
        .into_iter()
        .filter(|settings| {
            matches!(
                settings,
                AttentionRoutineSettings::CubeStaged(settings)
                    if settings.queries == QueryOrder::LastFirst
                        && (is_multi_query_held(&settings.microkernel)
                            || is_stage_held_two_by_two(&settings.microkernel))
            )
        })
        .collect();
    let last_arrival = Forward::new(AttentionKernel::HypercubeLastArrivalFragment);
    let last_arrival_settings: Vec<_> = last_arrival
        .settings()
        .into_iter()
        .filter(|settings| {
            matches!(
                settings,
                AttentionRoutineSettings::HypercubeLastArrivalFragment(settings)
                    if is_multi_query_held(&settings.microkernel.cube)
                        && matches!(settings.cubes_along_keys.get(), 2 | 4 | 8)
            )
        })
        .collect();
    if staged_settings.is_empty() && last_arrival_settings.is_empty() {
        eprintln!(
            "SKIPPED attention::hypercube::fragment::multi_query_last_arrival_and_single_buffered_held_query_match_host: no manual-MMA swizzled settings on this device"
        );
        return;
    }
    assert!(
        staged_settings.iter().any(|settings| matches!(
            settings,
            AttentionRoutineSettings::CubeStaged(s)
                if is_stage_held_two_by_two(&s.microkernel)
        )),
        "expected (2, 2, 4, 1, LhsHolder::Stage) single-buffered swizzled setting"
    );
    assert!(staged_settings.len() >= 4);
    assert!(!last_arrival_settings.is_empty());
    staged.check(staged.at(staged_settings, &[CAUSAL_PAGED_FP8_D64]));
    last_arrival.check(last_arrival.at(
        last_arrival_settings.iter().copied(),
        &[CAUSAL_PAGED_FP8_D64],
    ));

    let reused = Forward::on_one_workspace(AttentionKernel::HypercubeLastArrivalFragment, 2);
    reused.check(reused.at(
        last_arrival_settings.into_iter().take(1),
        &[CAUSAL_PAGED_FP8_D64],
    ));
}

/// `HypercubeLastArrivalFragment` over `AttentionQueries::Packed` (`QueryLayout::EndToEnd`) with
/// paged `e4m3` KV caches (`f16` queries, `head_dim = 64`, `page_size = 64`, `8:2` GQA): verifies
/// single-sequence and multi-sequence ragged runs (including empty runs, short runs below one box,
/// non-multiples of a box, `heads ∈ {2, 4}`, `pq ∈ {1, 2}`, `pv ∈ {1, 2}`, `splits ∈ {2, 4, 8}`,
/// causal and unmasked, with and without `logsumexp`, and consecutive launches reusing one
/// workspace) match per-sequence dense `CubeStaged` output with no cross-sequence corruption.
#[test]
fn end_to_end_last_arrival_fragment_matches_dense_and_host() {
    use cubecl::ir::{ElemType, UIntKind};
    use cubecl::std::tensor::TensorHandle;
    use cubecl::zspace::Shape;
    use cubek_attention::{
        Attention, AttentionCache, AttentionCandidate, AttentionQueries, AttentionScoring,
        AttentionStrategy, AttentionTensors, AttentionWorkspace, CacheScales, KvSource, ScoreScale,
    };
    use cubek_std::Hardware;
    use cubek_std::band::BandAnchor;
    use cubek_std::tensor::PlainTensor;
    use cubek_test_utils::{HostData, HostDataType, TestInput};

    const HEADS: usize = 8;
    const KV_HEADS: usize = 2;
    const HEAD_DIM: usize = 64;
    const PAGE_SIZE: usize = 64;
    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);
    const E4M3: ElemType = ElemType::Float(FloatKind::E4M3);
    const U32: ElemType = ElemType::UInt(UIntKind::U32);

    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);

    let upload = |data: Vec<f32>, s: &[usize], elem: ElemType| -> PlainTensor {
        PlainTensor::from_handle(
            TestInput::builder(client.clone(), Shape::from(s))
                .dtype(elem)
                .custom(data)
                .generate_without_host_data(),
        )
    };
    let upload_f16 = |data: &[f32], s: &[usize]| upload(data.to_vec(), s, F16);
    let upload_e4m3 = |data: &[f32], s: &[usize]| upload(data.to_vec(), s, E4M3);
    let upload_u32 =
        |vals: &[u32], s: &[usize]| upload(vals.iter().map(|&v| v as f32).collect(), s, U32);
    let empty_plain = |s: &[usize], elem: ElemType| -> (TensorHandle, PlainTensor) {
        PlainTensor::empty_contiguous(&client, s.into(), elem)
    };
    let fill_pseudo = |len: usize, seed: u32, amp: f32| -> Vec<f32> {
        let mut x = seed.wrapping_add(0x9E37_79B9);
        (0..len)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                let u = (x & 0xFFFF) as f32 / 32768.0 - 1.0;
                u * amp
            })
            .collect()
    };

    let build_paged_kv =
        |k_data: &[f32], v_data: &[f32], batch: usize, seq_kv: usize| -> KvSource {
            let pages_per_seq = seq_kv.div_ceil(PAGE_SIZE);
            let total_pages = batch * pages_per_seq;
            let mut k_pool = vec![0f32; total_pages * KV_HEADS * PAGE_SIZE * HEAD_DIM];
            let mut v_pool = vec![0f32; total_pages * KV_HEADS * PAGE_SIZE * HEAD_DIM];
            let mut table = vec![0u32; batch * pages_per_seq];
            for b in 0..batch {
                for p in 0..pages_per_seq {
                    // Shuffle logical -> physical page mapping to catch indexing bugs.
                    let phys = (b * pages_per_seq + p + 1) % total_pages;
                    table[b * pages_per_seq + p] = phys as u32;
                    for kv in 0..KV_HEADS {
                        for off in 0..PAGE_SIZE {
                            let s = p * PAGE_SIZE + off;
                            if s < seq_kv {
                                for d in 0..HEAD_DIM {
                                    let src = ((b * KV_HEADS + kv) * seq_kv + s) * HEAD_DIM + d;
                                    let dst =
                                        ((phys * KV_HEADS + kv) * PAGE_SIZE + off) * HEAD_DIM + d;
                                    k_pool[dst] = k_data[src];
                                    v_pool[dst] = v_data[src];
                                }
                            }
                        }
                    }
                }
            }
            KvSource::new(AttentionCache::Float {
                key: upload_e4m3(&k_pool, &[total_pages, KV_HEADS, PAGE_SIZE, HEAD_DIM]),
                value: upload_e4m3(&v_pool, &[total_pages, KV_HEADS, PAGE_SIZE, HEAD_DIM]),
                scales: CacheScales::default(),
                blocks: None,
            })
            .paged(upload_u32(&table, &[batch, pages_per_seq]))
        };

    let candidate_settings: Vec<AttentionRoutineSettings> = AttentionCandidate::list(&hw)
        .into_iter()
        .map(|c| *c.settings())
        .filter(|s| {
            let AttentionRoutineSettings::HypercubeLastArrivalFragment(cfg) = s else {
                return false;
            };
            let cube = &cfg.microkernel.cube;
            let pq = cube.planes_along_queries.get();
            let pv = cube.planes_along_values.get();
            let heads = cube.heads.get();
            let splits = cfg.cubes_along_keys.get();
            cube.plane.seq_q.get() == 2
                && cube.plane.seq_kv.get() == 2
                && cube.plane.query == LhsHolder::Registers
                && cube.layout == StageLayout::SwizzledBlocks
                && cube.pipelining.in_flight_stage_count.get() == 1
                && matches!(splits, 2 | 4 | 8)
                && matches!((heads, pq, pv), (4, 1, 1) | (2, 2, 1) | (4, 1, 2))
        })
        .collect();
    if candidate_settings.is_empty() {
        eprintln!(
            "SKIPPED attention::hypercube::fragment::end_to_end_last_arrival_fragment_matches_dense_and_host: no manual-MMA last-arrival fragment settings on this device"
        );
        return;
    }

    struct PackedCase {
        name: &'static str,
        queries: &'static [usize],
        lengths: &'static [usize],
        seq_kv: usize,
        causal: bool,
        with_lse: bool,
        reuse_launches: usize,
    }
    let cases = [
        PackedCase {
            name: "b1_qc64_causal_lse",
            queries: &[64],
            lengths: &[1024],
            seq_kv: 1024,
            causal: true,
            with_lse: true,
            reuse_launches: 2,
        },
        PackedCase {
            name: "b1_qc130_all_nolse",
            queries: &[130],
            lengths: &[1024],
            seq_kv: 1024,
            causal: false,
            with_lse: false,
            reuse_launches: 1,
        },
        PackedCase {
            name: "b3_17_0_73_causal_lse",
            queries: &[17, 0, 73],
            lengths: &[193, 0, 256],
            seq_kv: 256,
            causal: true,
            with_lse: true,
            reuse_launches: 2,
        },
        PackedCase {
            name: "b3_5_64_19_all_nolse",
            queries: &[5, 64, 19],
            lengths: &[129, 256, 77],
            seq_kv: 256,
            causal: false,
            with_lse: false,
            reuse_launches: 1,
        },
        PackedCase {
            name: "b3_1_0_1_causal_lse",
            queries: &[1, 0, 1],
            lengths: &[193, 0, 77],
            seq_kv: 256,
            causal: true,
            with_lse: true,
            reuse_launches: 2,
        },
    ];

    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
    let check_close = |got: f32, want: f32, label: &str| {
        let tol = 3e-2 * (1.0 + want.abs());
        assert!(
            got.is_finite() && (got - want).abs() <= tol,
            "{label}: got={got} want={want} diff={} tol={tol}",
            (got - want).abs()
        );
    };

    for (ci, case) in cases.iter().enumerate() {
        let batch = case.queries.len();
        let total_q: usize = case.queries.iter().sum();
        let longest_q = *case.queries.iter().max().unwrap();
        let visibility = if case.causal {
            AttentionVisibility::Causal {
                anchor: BandAnchor::Last,
            }
        } else {
            AttentionVisibility::All
        };
        let scoring = AttentionScoring {
            visibility,
            scale: ScoreScale::Custom(scale),
        };

        let q_data = fill_pseudo(total_q * HEADS * HEAD_DIM, 11 + ci as u32 * 97, 0.8);
        let k_data = fill_pseudo(
            batch * KV_HEADS * case.seq_kv * HEAD_DIM,
            29 + ci as u32 * 53,
            0.8,
        );
        let v_data = fill_pseudo(
            batch * KV_HEADS * case.seq_kv * HEAD_DIM,
            47 + ci as u32 * 31,
            0.8,
        );
        let ends: Vec<u32> = case
            .queries
            .iter()
            .scan(0u32, |acc, &q| {
                *acc += q as u32;
                Some(*acc)
            })
            .collect();
        let lengths_u32: Vec<u32> = case.lengths.iter().map(|&l| l as u32).collect();

        // Compute per-sequence dense `CubeStaged` references.
        let mut ref_outs: Vec<Option<(HostData, Option<HostData>)>> = Vec::with_capacity(batch);
        let mut q_start = 0usize;
        for (b, &qc) in case.queries.iter().enumerate() {
            if qc == 0 {
                ref_outs.push(None);
                continue;
            }
            let mut q_seq = vec![0f32; HEADS * qc * HEAD_DIM];
            for h in 0..HEADS {
                for q in 0..qc {
                    let src = ((q_start + q) * HEADS + h) * HEAD_DIM;
                    let dst = (h * qc + q) * HEAD_DIM;
                    q_seq[dst..dst + HEAD_DIM].copy_from_slice(&q_data[src..src + HEAD_DIM]);
                }
            }
            let kv_slice = KV_HEADS * case.seq_kv * HEAD_DIM;
            let kv_ref = build_paged_kv(
                &k_data[b * kv_slice..(b + 1) * kv_slice],
                &v_data[b * kv_slice..(b + 1) * kv_slice],
                1,
                case.seq_kv,
            );
            let (out_h, out_t) = empty_plain(&[1, qc, HEADS, HEAD_DIM], F16);
            let mut tensors = AttentionTensors::attention(
                &client,
                AttentionQueries::Dense {
                    query: upload_f16(&q_seq, &[1, HEADS, qc, HEAD_DIM]),
                    lengths: upload_u32(&[lengths_u32[b]], &[1]),
                },
                kv_ref,
                scoring,
                out_t,
            )
            .expect("dense ref tensors");
            let lse_h = if case.with_lse {
                let (h, t) = empty_plain(&[1, HEADS, qc], F32);
                tensors = tensors.with_logsumexp(t).expect("ref lse");
                Some(h)
            } else {
                None
            };
            let ref_attn = Attention::new(AttentionStrategy::Specific(AttentionKernel::CubeStaged));
            let ws = AttentionWorkspace::allocate(&client, ref_attn.workspace_bytes(&tensors));
            ref_attn
                .execute(&tensors.with_workspace(ws))
                .expect("dense CubeStaged ref runs");
            let out_host = HostData::from_tensor_handle(&client, out_h, HostDataType::F32);
            let lse_host =
                lse_h.map(|h| HostData::from_tensor_handle(&client, h, HostDataType::F32));
            ref_outs.push(Some((out_host, lse_host)));
            q_start += qc;
        }

        // Test each matching HypercubeLastArrivalFragment setting on packed EndToEnd queries.
        let mut ran = 0usize;
        for setting in &candidate_settings {
            let attn = Attention::new(AttentionStrategy::Configured(*setting));
            let mut ws_opt: Option<AttentionWorkspace> = None;

            for launch in 0..case.reuse_launches {
                let (out_h, out_t) = empty_plain(&[total_q, HEADS, HEAD_DIM], F16);
                let mut tensors = AttentionTensors::attention(
                    &client,
                    AttentionQueries::Packed {
                        query: upload_f16(&q_data, &[total_q, HEADS, HEAD_DIM]),
                        ends: upload_u32(&ends, &[batch]),
                        longest: longest_q,
                        lengths: upload_u32(&lengths_u32, &[batch]),
                    },
                    build_paged_kv(&k_data, &v_data, batch, case.seq_kv),
                    scoring,
                    out_t,
                )
                .expect("packed tensors");
                let lse_h = if case.with_lse {
                    let (h, t) = empty_plain(&[total_q, HEADS], F32);
                    tensors = tensors.with_logsumexp(t).expect("packed lse");
                    Some(h)
                } else {
                    None
                };
                let ws = ws_opt
                    .get_or_insert_with(|| {
                        AttentionWorkspace::allocate(&client, attn.workspace_bytes(&tensors))
                    })
                    .clone();
                let res = attn.execute(&tensors.with_workspace(ws));
                if let Err(err) = res {
                    assert!(
                        !err.is_broken(),
                        "{} launch={launch} {setting}: broken launch: {err:?}",
                        case.name
                    );
                    continue;
                }
                ran += 1;

                let got_out = HostData::from_tensor_handle(&client, out_h, HostDataType::F32);
                let got_lse =
                    lse_h.map(|h| HostData::from_tensor_handle(&client, h, HostDataType::F32));
                let mut run_start = 0usize;
                for (b, &qc) in case.queries.iter().enumerate() {
                    if qc == 0 {
                        continue;
                    }
                    let (want_out, want_lse) = ref_outs[b].as_ref().unwrap();
                    for q in 0..qc {
                        for h in 0..HEADS {
                            for d in 0..HEAD_DIM {
                                check_close(
                                    got_out.get_f32(&[run_start + q, h, d]),
                                    want_out.get_f32(&[0, q, h, d]),
                                    &format!(
                                        "{} launch={launch} {setting} out b={b} q={q} h={h} d={d}",
                                        case.name
                                    ),
                                );
                            }
                            if let (Some(gl), Some(wl)) = (&got_lse, want_lse) {
                                check_close(
                                    gl.get_f32(&[run_start + q, h]),
                                    wl.get_f32(&[0, h, q]),
                                    &format!(
                                        "{} launch={launch} {setting} lse b={b} q={q} h={h}",
                                        case.name
                                    ),
                                );
                            }
                        }
                    }
                    run_start += qc;
                }
            }
        }
        assert!(
            ran > 0,
            "{}: no HypercubeLastArrivalFragment setting ran (all declined)",
            case.name
        );
    }
}
