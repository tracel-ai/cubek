//! The cube shuffle routine: a cube's planes of shuffles reading each step's keys where they lie.

use cubek_attention::kernels::CubeShuffleAttentionRoutine;
use cubek_test_utils::ScopeChecker;

use crate::attention::{
    DECODE_BLIND_ROW_DISTANCE, DECODE_LENGTHS_DISTANCE, DECODE_SINKS, DECODE_WIDE_SINKS, DECODES,
    DECODES_DISTANCE, DECODES_SINKS, DECODES_WIDE_FP8, DECODES_WIDE_FP8_SINKS,
    DECODES_WIDE_PAGED_DISTANCE, DECODES_WIDE_PAGED_SINKS, DECODES_WIDE_PER_TENSOR, Forward,
    PROMPT_BLIND_ROW_DISTANCE, PROMPT_LENGTHS_DISTANCE, PROMPTS, PROMPTS_DISTANCE, PROMPTS_SINKS,
    PROMPTS_WIDE_FP8, PROMPTS_WIDE_FP8_SINKS, PROMPTS_WIDE_PAGED_SINKS, PROMPTS_WIDE_PER_TENSOR,
};

/// The cube shuffle routine's lead on every prompt and decode case.
#[test]
fn the_cube_shuffle_routine_matches_the_host() {
    let forward = Forward::new(CubeShuffleAttentionRoutine);
    let cases = [PROMPTS.as_slice(), DECODES.as_slice()].concat();
    forward.check(forward.at_its_lead(&cases));
}

/// Every setting over a decode step of every FP8 cache, and the lead over a prompt of each: the
/// planes widen the `e4m3` keys or values into the sum as they read them, the route a prompt
/// over `e4m3` values takes.
#[test]
fn every_cube_shuffle_setting_reads_every_fp8_cache() {
    let forward = Forward::new(CubeShuffleAttentionRoutine);
    forward.check(forward.at_every_setting(&DECODES_WIDE_FP8));
    forward.check(forward.at_its_lead(&PROMPTS_WIDE_FP8));
}

/// Every setting over a decode step of a cache quantized per tensor, and the lead over a prompt of
/// it: the planes read the keys and values as stored, and take each side's scale on once, the
/// keys' on every score and the values' on every weight.
#[test]
fn every_cube_shuffle_setting_reads_a_cache_quantized_per_tensor() {
    let forward = Forward::new(CubeShuffleAttentionRoutine);
    forward.check(forward.at_every_setting(&DECODES_WIDE_PER_TENSOR));
    forward.check(forward.at_its_lead(&PROMPTS_WIDE_PER_TENSOR));
}

/// The cube shuffle routine's lead under a distance bias, at every prompt and decode placement:
/// its planes keep their scores in log2, and take the bias in the same units.
#[test]
fn the_cube_shuffle_routine_adds_a_distance_bias() {
    let forward = Forward::new(CubeShuffleAttentionRoutine);
    let cases = [PROMPTS_DISTANCE.as_slice(), DECODES_DISTANCE.as_slice()].concat();
    forward.check(forward.at_its_lead(&cases));
}

/// Every cube shuffle setting under a distance bias on a decode step: a setting that keeps several
/// keys in flight reads each key's own distance.
#[test]
fn every_cube_shuffle_setting_adds_a_distance_bias() {
    let forward = Forward::new(CubeShuffleAttentionRoutine);
    forward.check(forward.at_every_setting(&DECODES_DISTANCE));
}

/// The cube shuffle routine's lead under a distance bias over a paged cache, `f16` and `e4m3`.
#[test]
fn the_cube_shuffle_routine_reads_a_distance_bias_over_a_paged_cache() {
    let forward = Forward::new(CubeShuffleAttentionRoutine);
    forward.check(forward.at_its_lead(&DECODES_WIDE_PAGED_DISTANCE));
}

/// A row that sees no key takes no bias: it writes zeros and the minimum logsumexp.
#[test]
fn the_cube_shuffle_routine_biases_no_key_a_row_does_not_see() {
    let forward = Forward::new(CubeShuffleAttentionRoutine);
    forward.check(forward.at_its_lead(&[PROMPT_BLIND_ROW_DISTANCE, DECODE_BLIND_ROW_DISTANCE]));
}

/// The cube shuffle routine's lead under a distance bias over sequences attending fewer keys than
/// the cache holds, each its own number.
#[test]
fn the_cube_shuffle_routine_adds_a_distance_bias_per_sequence_length() {
    let forward = Forward::new(CubeShuffleAttentionRoutine);
    forward.check(forward.at_its_lead(&[PROMPT_LENGTHS_DISTANCE, DECODE_LENGTHS_DISTANCE]));
}

/// The cube shuffle routine's lead taking in a logit with no value a row, at every prompt and
/// decode case: its planes keep their scores in log2 and take the logit in natural units, once,
/// after their teams merge.
#[test]
fn the_cube_shuffle_routine_takes_in_sinks() {
    let forward = Forward::new(CubeShuffleAttentionRoutine);
    let cases = [PROMPTS_SINKS.as_slice(), DECODES_SINKS.as_slice()].concat();
    forward.check(forward.at_its_lead(&cases));
}

/// Every cube shuffle setting taking in a logit a row on a decode step: the settings whose planes
/// split the keys merge their rows in shared memory, and take the logit in there.
#[test]
fn every_cube_shuffle_setting_takes_in_sinks() {
    let forward = Forward::new(CubeShuffleAttentionRoutine);
    forward.check(forward.at_every_setting(&[DECODE_SINKS, DECODE_WIDE_SINKS]));
}

/// The cube shuffle routine taking in a logit over every FP8 cache and a paged cache: the logit
/// is read apart from the keys, whichever way they are read.
#[test]
fn the_cube_shuffle_routine_takes_in_sinks_over_fp8_and_paged_caches() {
    let forward = Forward::new(CubeShuffleAttentionRoutine);
    forward.check(forward.at_its_lead(&DECODES_WIDE_FP8_SINKS));
    forward.check(forward.at_its_lead(&PROMPTS_WIDE_FP8_SINKS));
    forward.check(forward.at_its_lead(&DECODES_WIDE_PAGED_SINKS));
    forward.check(forward.at_its_lead(&PROMPTS_WIDE_PAGED_SINKS));
}
