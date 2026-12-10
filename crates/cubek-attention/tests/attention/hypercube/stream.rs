//! The stream of plane fragments: every box's keys on one line its cubes share in runs, a run
//! holding a box whole writing it, and the runs sharing one leaving partials the last merges.

use cubek_attention::kernels::HypercubeStreamFragmentAttentionRoutine;
use cubek_test_utils::ScopeChecker;

use crate::attention::{
    Forward, PROMPT_WIDE, PROMPT_WIDE_SINKS, PROMPTS, PROMPTS_DISTANCE, PROMPTS_SINKS,
    PROMPTS_WIDE_FP8, PROMPTS_WIDE_FP8_SINKS, PROMPTS_WIDE_PAGED_SINKS, PROMPTS_WIDE_PER_TENSOR,
};

/// The routine's lead on every prompt case.
#[test]
fn the_hypercube_stream_routine_matches_the_host() {
    let forward = Forward::new(HypercubeStreamFragmentAttentionRoutine);
    forward.check(forward.at_its_lead(&PROMPTS));
}

/// Every setting the routine lists at a model's head dim.
#[test]
fn every_hypercube_stream_setting_matches_the_host_at_a_head_dim_of_128() {
    let forward = Forward::new(HypercubeStreamFragmentAttentionRoutine);
    forward.check(forward.at_every_setting(&[PROMPT_WIDE]));
}

/// Every setting the routine lists over every FP8 cache at a model's head dim: the score on the
/// device's FP8 instruction, the `f16` query converted ahead, and `e4m3` values multiplied on it
/// beside the probabilities cast to `e4m3`, or widened to the query's element by their stage.
#[test]
fn every_hypercube_stream_setting_reads_every_fp8_cache() {
    let forward = Forward::new(HypercubeStreamFragmentAttentionRoutine);
    forward.check(forward.at_every_setting(&PROMPTS_WIDE_FP8));
}

/// Every setting the routine lists over a cache quantized per tensor at a model's head dim: a run
/// holding a box whole and runs leaving partials alike drain under the values' scale.
#[test]
fn every_hypercube_stream_setting_reads_a_cache_quantized_per_tensor() {
    let forward = Forward::new(HypercubeStreamFragmentAttentionRoutine);
    forward.check(forward.at_every_setting(&PROMPTS_WIDE_PER_TENSOR));
}

/// The routine's lead under a distance bias, a box's keys on runs its cubes share.
#[test]
fn the_hypercube_stream_routine_adds_a_distance_bias() {
    let forward = Forward::new(HypercubeStreamFragmentAttentionRoutine);
    forward.check(forward.at_its_lead(&PROMPTS_DISTANCE));
}

/// The routine's lead taking in a logit with no value a row: a run holding a box whole takes it in
/// as the cube routine does, and the last run of a box several share takes it in once, after the
/// merge of their slots.
#[test]
fn the_hypercube_stream_routine_takes_in_sinks() {
    let forward = Forward::new(HypercubeStreamFragmentAttentionRoutine);
    forward.check(forward.at_its_lead(&PROMPTS_SINKS));
}

/// Every setting the routine lists taking in a logit a row at a model's head dim: the settings
/// that cut a box's keys into several runs merge them.
#[test]
fn every_hypercube_stream_setting_takes_in_sinks() {
    let forward = Forward::new(HypercubeStreamFragmentAttentionRoutine);
    forward.check(forward.at_every_setting(&[PROMPT_WIDE_SINKS]));
}

/// The routine's lead taking in a logit over every FP8 cache and a paged cache.
#[test]
fn the_hypercube_stream_routine_takes_in_sinks_over_fp8_and_paged_caches() {
    let forward = Forward::new(HypercubeStreamFragmentAttentionRoutine);
    forward.check(forward.at_its_lead(&PROMPTS_WIDE_FP8_SINKS));
    forward.check(forward.at_its_lead(&PROMPTS_WIDE_PAGED_SINKS));
}
