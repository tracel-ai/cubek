//! The cube shuffle routine: a cube's planes of shuffles reading each step's keys where they lie.

use core::num::NonZeroUsize;
use cubek_attention::{AttentionKernel, CubeShuffleAttentionRoutineSettings};
use cubek_microkernel::attention::cube::CubeUnstagedAttentionMicrokernelSettings;
use cubek_test_utils::ScopeChecker;

use crate::attention::{
    DECODE, DECODE_WINDOWED_LONG_PAGED, DECODES, DECODES_DISTANCE, DECODES_SINKS, DECODES_WIDE_FP8,
    DECODES_WIDE_PAGED_DISTANCE, DECODES_WIDE_PER_TENSOR, DECODES_WIDE_SINKS,
    DECODES_WINDOWED_LONG_DISTANCE, DECODES_WINDOWED_LONG_SINKS, Forward, PROMPT,
    PROMPT_WINDOWED_FIRST_LONG, PROMPT_WINDOWED_LONG, PROMPT_WINDOWED_LONG_PAGED, PROMPTS,
    PROMPTS_DISTANCE, PROMPTS_SINKS, PROMPTS_WIDE_FP8, PROMPTS_WIDE_PER_TENSOR, PROMPTS_WIDE_SINKS,
    PROMPTS_WINDOWED_LONG_DISTANCE, PROMPTS_WINDOWED_LONG_SINKS,
};

/// The cube shuffle routine's lead on every prompt and decode case.
#[test]
fn the_cube_shuffle_routine_matches_the_host() {
    let forward = Forward::new(AttentionKernel::CubeShuffle);
    let cases = [PROMPTS.as_slice(), DECODES.as_slice()].concat();
    forward.check(forward.at_its_lead(&cases));
}

/// Every setting over a decode step of every FP8 cache, and the lead over a prompt of each: the
/// planes widen the `e4m3` keys or values into the sum as they read them, the route a prompt
/// over `e4m3` values takes.
#[test]
fn every_cube_shuffle_setting_reads_every_fp8_cache() {
    let forward = Forward::new(AttentionKernel::CubeShuffle);
    forward.check(forward.at_every_setting(&DECODES_WIDE_FP8));
    forward.check(forward.at_its_lead(&PROMPTS_WIDE_FP8));
}

/// Every setting over a decode step of a cache quantized per tensor, and the lead over a prompt of
/// it: the planes read the keys and values as stored, and take each side's scale on once, the
/// keys' on every score and the values' on every weight.
#[test]
fn every_cube_shuffle_setting_reads_a_cache_quantized_per_tensor() {
    let forward = Forward::new(AttentionKernel::CubeShuffle);
    forward.check(forward.at_every_setting(&DECODES_WIDE_PER_TENSOR));
    forward.check(forward.at_its_lead(&PROMPTS_WIDE_PER_TENSOR));
}

/// The cube shuffle routine's lead under a distance bias, at every prompt placement: its planes
/// keep their scores in log2, and take the bias in the same units.
#[test]
fn the_cube_shuffle_routine_adds_a_distance_bias() {
    let forward = Forward::new(AttentionKernel::CubeShuffle);
    forward.check(forward.at_its_lead(&PROMPTS_DISTANCE));
    forward.check(forward.at_its_lead(&PROMPTS_WINDOWED_LONG_DISTANCE));
    forward.check(forward.at_its_lead(&DECODES_WINDOWED_LONG_DISTANCE));
}

/// Every cube shuffle setting under a distance bias on a decode step, at every placement: a
/// setting that keeps several keys in flight reads each key's own distance.
#[test]
fn every_cube_shuffle_setting_adds_a_distance_bias() {
    let forward = Forward::new(AttentionKernel::CubeShuffle);
    forward.check(forward.at_every_setting(&DECODES_DISTANCE));
}

/// The cube shuffle routine's lead under a distance bias over a paged cache, `f16` and `e4m3`.
#[test]
fn the_cube_shuffle_routine_reads_a_distance_bias_over_a_paged_cache() {
    let forward = Forward::new(AttentionKernel::CubeShuffle);
    forward.check(forward.at_its_lead(&DECODES_WIDE_PAGED_DISTANCE));
}

/// The cube shuffle routine's lead with sinks, at every prompt and decode case, over paged and
/// listed caches too: its planes split each head's keys and merge their rows.
#[test]
fn the_cube_shuffle_routine_takes_in_sinks() {
    let forward = Forward::new(AttentionKernel::CubeShuffle);
    let cases = [
        PROMPTS_SINKS.as_slice(),
        &DECODES_SINKS,
        &PROMPTS_WIDE_SINKS,
        &DECODES_WIDE_SINKS,
    ]
    .concat();
    forward.check(forward.at_its_lead(&cases));
    forward.assert_a_negligible_sink_changes_no_bit(&[PROMPT, DECODE]);
    forward.check(forward.at_its_lead(&PROMPTS_WINDOWED_LONG_SINKS));
    forward.check(forward.at_its_lead(&DECODES_WINDOWED_LONG_SINKS));
}

/// One plane along each head's keys takes its rows' sinks in as it stores them, over steps and
/// over pages.
#[test]
fn one_plane_along_the_keys_takes_in_sinks() {
    let forward = Forward::new(AttentionKernel::CubeShuffle);
    let lead = CubeShuffleAttentionRoutineSettings::DEFAULT;
    let whole = CubeShuffleAttentionRoutineSettings {
        microkernel: CubeUnstagedAttentionMicrokernelSettings {
            planes_along_keys: NonZeroUsize::MIN,
            ..lead.microkernel
        },
        ..lead
    };
    let cases = [PROMPTS_SINKS.as_slice(), &PROMPTS_WIDE_SINKS].concat();
    forward.check(forward.at([whole], &cases));
}

/// The cube shuffle routine over long sliding-window cases, both unpaged and paged.
#[test]
fn cube_shuffle_windowed_long_matches_the_host() {
    let forward = Forward::new(AttentionKernel::CubeShuffle);
    forward.check(forward.at_its_lead(&[
        DECODE_WINDOWED_LONG_PAGED,
        PROMPT_WINDOWED_LONG,
        PROMPT_WINDOWED_LONG_PAGED,
        PROMPT_WINDOWED_FIRST_LONG,
    ]));
}
