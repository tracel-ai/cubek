//! The cube shuffle routine: a cube's planes of shuffles reading each step's keys where they lie.

use cubek_attention::{AttentionKernel, AttentionRoutineSettings};
use cubek_test_utils::ScopeChecker;

use crate::attention::{
    AttentionCase, DECODE_WIDE_BF16_FP8, DECODE_WINDOWED_LONG_PAGED, DECODES, DECODES_DISTANCE,
    DECODES_WIDE_FP8, DECODES_WIDE_MIXED_FP8_PER_TENSOR, DECODES_WIDE_PAGED,
    DECODES_WIDE_PAGED_DISTANCE, DECODES_WIDE_PER_TENSOR, DECODES_WINDOWED_LONG_DISTANCE, Forward,
    LOOKAHEAD_OVER_UNEQUAL_RUNS, LOOKAHEADS, PROMPT_WINDOWED_FIRST_LONG, PROMPT_WINDOWED_LONG,
    PROMPT_WINDOWED_LONG_PAGED, PROMPTS, PROMPTS_DISTANCE, PROMPTS_WIDE_FP8,
    PROMPTS_WIDE_PER_TENSOR, PROMPTS_WINDOWED_LONG_DISTANCE,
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

/// The routine's lead under a lookahead, at the edges of its boxes.
#[test]
fn the_cube_shuffle_routine_sees_its_lookahead() {
    let forward = Forward::new(AttentionKernel::CubeShuffle);
    forward.check(forward.at_its_lead(&LOOKAHEADS));
}

#[test]
fn the_cube_shuffle_routine_sees_its_lookahead_over_queries_end_to_end() {
    let forward = Forward::new(AttentionKernel::CubeShuffle);
    let end_to_end = LOOKAHEADS.map(|case| AttentionCase {
        end_to_end: true,
        ..case
    });
    forward.check(forward.at_its_lead(&end_to_end));
    forward.check(forward.at_its_lead(&[LOOKAHEAD_OVER_UNEQUAL_RUNS]));
}

/// `Q = BF16` over `e4m3` keys and values: SWAR repack runs on the `f32` query path with the
/// `256.0` unscale folded into `score_scale` and `value_scale`.
#[test]
fn cube_shuffle_reads_bf16_query_over_fp8_cache() {
    let forward = Forward::new(AttentionKernel::CubeShuffle);
    forward.check(forward.at_its_lead(&[DECODE_WIDE_BF16_FP8]));
}

/// Mixed `(e4m3, f16)` and `(f16, e4m3)` caches with non-unit per-tensor scales exercise
/// independent `score_scale` and `value_scale` unscaling.
#[test]
fn cube_shuffle_reads_mixed_fp8_cache_per_tensor() {
    let forward = Forward::new(AttentionKernel::CubeShuffle);
    forward.check(forward.at_its_lead(&DECODES_WIDE_MIXED_FP8_PER_TENSOR));
}

/// Eight units per key on paged `f16` query over `e4m3` keys and values.
#[test]
fn cube_shuffle_units_8_reads_paged_fp8_decode() {
    let forward = Forward::new(AttentionKernel::CubeShuffle);
    let units_8 = forward.settings().into_iter().filter(|settings| {
        matches!(
            settings,
            AttentionRoutineSettings::CubeShuffle(settings)
                if settings.microkernel.plane.units_per_key.get() == 8
        )
    });
    forward.check(forward.at(units_8, &[DECODES_WIDE_PAGED[1]]));
}
