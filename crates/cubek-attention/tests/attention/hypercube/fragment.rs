//! The hypercube of plane fragments: each box's keys cut across its cubes, the split-keys merge
//! launched after it merging the partials they leave.

use cubek_attention::{AttentionKernel, AttentionRoutineSettings};
use cubek_test_utils::ScopeChecker;

use crate::attention::{
    DECODE_WINDOWED_LONG, DECODES_WIDE_PAGED, Forward, PROMPT_PAGED_F32, PROMPT_SUNK_FP8,
    PROMPT_WIDE, PROMPT_WINDOWED_FIRST_LONG, PROMPT_WINDOWED_LONG, PROMPTS, PROMPTS_DISTANCE,
    PROMPTS_WIDE_FP8, PROMPTS_WIDE_PAGED_FP8, PROMPTS_WIDE_PER_TENSOR,
    PROMPTS_WINDOWED_LONG_DISTANCE, VERIFY_DISTANCE, VERIFY_HEAD_DIM_256, VERIFY_HEAD_DIM_256_FP8,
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
                            && settings.microkernel == cubek_microkernel::attention::hypercube::HypercubeStagedAttentionMicrokernelSettings::DEFAULT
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
