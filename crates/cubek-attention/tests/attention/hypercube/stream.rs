//! The stream of plane fragments: every box's keys on one line its cubes share in runs, a run
//! holding a box whole writing it, and the runs sharing one leaving partials the last merges.

use cubek_attention::kernels::HypercubeStreamFragmentAttentionRoutine;
use cubek_test_utils::ScopeChecker;

use crate::attention::{
    AttentionCase, Forward, PROMPT_HEAD_DIM_256, PROMPT_WIDE, PROMPTS, PROMPTS_WIDE_FP8,
    PROMPTS_WIDE_PER_TENSOR,
};
use cubecl::ir::FloatKind;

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

/// Multi-head small-q verification (`seq_q = 7`, `group = 6`, `head_dim = 256`, `f16` and `e4m3`
/// KV) exercises turn-serialized single-plane fragment partial drains in the shared stream launch.
#[test]
fn multi_head_hypercube_stream_matches_the_host_at_head_dim_256() {
    let forward = Forward::new(HypercubeStreamFragmentAttentionRoutine);
    let verify_f16 = AttentionCase {
        seq_q: 7,
        seq_kv: 300,
        ..PROMPT_HEAD_DIM_256
    };
    let verify_fp8 = AttentionCase {
        keys: FloatKind::E4M3,
        values: FloatKind::E4M3,
        ..verify_f16
    };
    let multi_head = forward.settings().into_iter().filter(|settings| {
        settings.cubes_per_worker.get() == 1 && settings.microkernel.cube.heads.get() > 1
    });
    forward.check(forward.at(multi_head, &[verify_f16, verify_fp8]));
}
