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
    DECODES_WIDE_PAGED_DISTANCE, Forward, PROMPT_PAGED_F32, PROMPT_SUNK_FP8, PROMPT_WIDE,
    PROMPT_WINDOWED_FIRST_LONG, PROMPT_WINDOWED_LONG, PROMPTS, PROMPTS_DISTANCE, PROMPTS_WIDE_FP8,
    PROMPTS_WIDE_PAGED_FP8, PROMPTS_WIDE_PER_TENSOR, PROMPTS_WINDOWED_LONG_DISTANCE,
    VERIFY_DISTANCE, VERIFY_HEAD_DIM_256, VERIFY_HEAD_DIM_256_FP8,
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

/// Multi-query causal paged FP8 KV attention (`seq_q = 64`, `seq_kv = 193`, `8:2` GQA,
/// `head_dim = 64`, `page_size = 64`) matches the host for the single-buffered `(2, 2)` and
/// `(2, 4)` register-held-query swizzled boxes under both `CubeStaged` and
/// `HypercubeLastArrivalFragment` (including consecutive launches reusing one workspace).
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

    let staged = Forward::new(AttentionKernel::CubeStaged);
    let staged_settings: Vec<_> = staged
        .settings()
        .into_iter()
        .filter(|settings| {
            matches!(
                settings,
                AttentionRoutineSettings::CubeStaged(settings)
                    if settings.queries == QueryOrder::LastFirst
                        && is_multi_query_held(&settings.microkernel)
            )
        })
        .collect();
    assert!(!staged_settings.is_empty());
    staged.check(staged.at(staged_settings, &[CAUSAL_PAGED_FP8_D64]));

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
    assert!(!last_arrival_settings.is_empty());
    last_arrival.check(last_arrival.at(last_arrival_settings.iter().copied(), &[CAUSAL_PAGED_FP8_D64]));

    let reused = Forward::on_one_workspace(AttentionKernel::HypercubeLastArrivalFragment, 2);
    reused.check(reused.at(last_arrival_settings.into_iter().take(1), &[CAUSAL_PAGED_FP8_D64]));
}
