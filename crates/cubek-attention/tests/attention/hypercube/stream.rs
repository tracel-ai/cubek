//! The stream of plane fragments: every box's keys on one line its cubes share in runs, a run
//! holding a box whole writing it, and the runs sharing one leaving partials the last merges.

use cubek_attention::{AttentionKernel, AttentionRoutineSettings};
use cubek_test_utils::ScopeChecker;

use crate::attention::{
    DECODE_WINDOWED_LONG, Forward, LOOKAHEAD_PAST_THE_WINDOW, LOOKAHEADS, PROMPT_PAGED_F32,
    PROMPT_WIDE, PROMPT_WINDOWED_FIRST_LONG, PROMPT_WINDOWED_LONG, PROMPTS, PROMPTS_DISTANCE,
    PROMPTS_WIDE_FP8, PROMPTS_WIDE_PAGED_FP8, PROMPTS_WIDE_PER_TENSOR,
    PROMPTS_WINDOWED_LONG_DISTANCE, VERIFY_DISTANCE, VERIFY_HEAD_DIM_256, VERIFY_HEAD_DIM_256_FP8,
};

/// The routine's lead on every prompt case.
#[test]
fn the_hypercube_stream_routine_matches_the_host() {
    let forward = Forward::new(AttentionKernel::HypercubeStreamFragment);
    forward.check(forward.at_its_lead(&PROMPTS));
}

/// Every setting the routine lists at a model's head dim.
#[test]
fn every_hypercube_stream_setting_matches_the_host_at_a_head_dim_of_128() {
    let forward = Forward::new(AttentionKernel::HypercubeStreamFragment);
    forward.check(forward.at_every_setting(&[PROMPT_WIDE]));
}

/// Every setting the routine lists over every FP8 cache at a model's head dim: the score on the
/// device's FP8 instruction, the `f16` query converted ahead, and `e4m3` values multiplied on it
/// beside the probabilities cast to `e4m3`, or widened to the query's element by their stage.
#[test]
fn every_hypercube_stream_setting_reads_every_fp8_cache() {
    let forward = Forward::new(AttentionKernel::HypercubeStreamFragment);
    forward.check(forward.at_every_setting(&PROMPTS_WIDE_FP8));
}

/// Every setting the routine lists over a cache quantized per tensor at a model's head dim: a run
/// holding a box whole and runs leaving partials alike drain under the values' scale.
#[test]
fn every_hypercube_stream_setting_reads_a_cache_quantized_per_tensor() {
    let forward = Forward::new(AttentionKernel::HypercubeStreamFragment);
    forward.check(forward.at_every_setting(&PROMPTS_WIDE_PER_TENSOR));
}

/// The routine's lead under a distance bias, a box's keys on runs its cubes share.
#[test]
fn the_hypercube_stream_routine_adds_a_distance_bias() {
    let forward = Forward::new(AttentionKernel::HypercubeStreamFragment);
    forward.check(forward.at_its_lead(&PROMPTS_DISTANCE));
    forward.check(forward.at_its_lead(&PROMPTS_WINDOWED_LONG_DISTANCE));
}

/// Multi-head small-q verification (`f16` KV) at head dim 256 in the shared stream launch.
#[test]
fn multi_head_hypercube_stream_matches_the_host_at_head_dim_256() {
    let forward = Forward::new(AttentionKernel::HypercubeStreamFragment);
    let multi_head = forward.settings().into_iter().filter(|settings| {
        matches!(
            settings,
            AttentionRoutineSettings::HypercubeStreamFragment(settings)
                if settings.cubes_per_worker.get() == 1 && settings.microkernel.cube.heads.get() > 1
        )
    });
    forward.check(forward.at(multi_head, &[VERIFY_HEAD_DIM_256]));
}

/// Multi-head small-q verification (`e4m3` KV) at head dim 256 in the shared stream launch.
#[test]
fn multi_head_hypercube_stream_reads_fp8_cache_at_head_dim_256() {
    let forward = Forward::new(AttentionKernel::HypercubeStreamFragment);
    let multi_head = forward.settings().into_iter().filter(|settings| {
        matches!(
            settings,
            AttentionRoutineSettings::HypercubeStreamFragment(settings)
                if settings.cubes_per_worker.get() == 1 && settings.microkernel.cube.heads.get() > 1
        )
    });
    forward.check(forward.at(multi_head, &[VERIFY_HEAD_DIM_256_FP8]));
}

/// The stream routine over long sliding-window cases: its shared line spans only the window's
/// maximum steps and each box maps its virtual slice into its global window range.
#[test]
fn hypercube_stream_windowed_long_matches_the_host() {
    let forward = Forward::new(AttentionKernel::HypercubeStreamFragment);
    forward.check(forward.at_its_lead(&[
        DECODE_WINDOWED_LONG,
        PROMPT_WINDOWED_LONG,
        PROMPT_WINDOWED_FIRST_LONG,
    ]));
}

/// Multi-head boxes under a distance bias: the heads share their keys and values, never a row of
/// the table.
#[test]
fn multi_head_hypercube_stream_adds_a_distance_bias() {
    let forward = Forward::new(AttentionKernel::HypercubeStreamFragment);
    let multi_head = forward.settings().into_iter().filter(|settings| {
        matches!(
            settings,
            AttentionRoutineSettings::HypercubeStreamFragment(settings)
                if settings.cubes_per_worker.get() == 1 && settings.microkernel.cube.heads.get() > 1
        )
    });
    forward.check(forward.at(multi_head, &[VERIFY_DISTANCE]));
}

/// Every stream-fragment setting over paged FP8 caches and the lead over a paged `f32` cache.
#[test]
fn every_hypercube_stream_setting_reads_every_paged_fp8_cache() {
    let forward = Forward::new(AttentionKernel::HypercubeStreamFragment);
    forward.check(forward.at_every_setting(&PROMPTS_WIDE_PAGED_FP8));
    forward.check(forward.at_its_lead(&[PROMPT_PAGED_F32]));
}

/// The routine's lead under a lookahead, at the edges of its boxes.
#[test]
fn the_hypercube_stream_routine_sees_its_lookahead() {
    let forward = Forward::new(AttentionKernel::HypercubeStreamFragment);
    forward.check(forward.at_its_lead(&LOOKAHEADS));
}

/// A box whose first query looks past the window walks more keys than its window spans.
#[test]
fn the_hypercube_stream_routine_walks_a_lookahead_past_its_window() {
    let forward = Forward::new(AttentionKernel::HypercubeStreamFragment);
    forward.check(forward.at_its_lead(&[LOOKAHEAD_PAST_THE_WINDOW]));
}
