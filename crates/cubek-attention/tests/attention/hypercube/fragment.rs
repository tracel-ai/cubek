//! The hypercube of plane fragments: each box's keys cut across its cubes, the split-keys merge
//! launched after it merging the partials they leave.

use cubek_attention::{AttentionKernel, AttentionRoutineSettings};
use cubek_test_utils::ScopeChecker;

use crate::attention::{
    Forward, PROMPT, PROMPT_SUNK_FP8, PROMPT_WIDE, PROMPTS, PROMPTS_DISTANCE, PROMPTS_SINKS,
    PROMPTS_WIDE_FP8, PROMPTS_WIDE_PER_TENSOR, PROMPTS_WIDE_SINKS,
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
}

/// The routine's lead with sinks, its keys split across cubes and merged by a second launch,
/// over paged and listed caches too.
#[test]
fn the_hypercube_fragment_routine_takes_in_sinks() {
    let forward = Forward::new(AttentionKernel::HypercubeFragmentPartial);
    let cases = [PROMPTS_SINKS.as_slice(), &PROMPTS_WIDE_SINKS].concat();
    forward.check(forward.at_its_lead(&cases));
    forward.assert_a_negligible_sink_changes_no_bit(&[PROMPT]);
}
