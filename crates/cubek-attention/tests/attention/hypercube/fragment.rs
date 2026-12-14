//! The hypercube of plane fragments: each box's keys cut across its cubes, the split-keys merge
//! launched after it merging the partials they leave.

use cubek_attention::kernels::HypercubeFragmentPartialAttentionRoutine;
use cubek_test_utils::ScopeChecker;

use crate::attention::{
    AttentionCase, Forward, PROMPT_HEAD_DIM_256, PROMPT_SUNK_FP8, PROMPT_WIDE, PROMPTS,
    PROMPTS_WIDE_FP8, PROMPTS_WIDE_PER_TENSOR,
};
use cubecl::ir::FloatKind;

/// The routine's lead, merged, on every prompt case.
#[test]
fn the_hypercube_fragment_routine_matches_the_host() {
    let forward = Forward::split_keys(HypercubeFragmentPartialAttentionRoutine);
    forward.check(forward.at_its_lead(&PROMPTS));
}

/// Every setting the routine lists at a model's head dim: the stages each cube hands on to the
/// partial it leaves are each a different kernel.
#[test]
fn every_hypercube_fragment_setting_matches_the_host_at_a_head_dim_of_128() {
    let forward = Forward::split_keys(HypercubeFragmentPartialAttentionRoutine);
    forward.check(forward.at_every_setting(&[PROMPT_WIDE]));
}

/// Every microkernel setting the routine lists, on eight cubes a box, over every FP8 cache at a
/// model's head dim: `e4m3` keys multiplied on the device's FP8 instruction, the query converted
/// ahead, or keys widened to the query's `f16` by their stage; `e4m3` values multiplied on it
/// beside the probabilities cast to `e4m3`, or widened to the query's `f16` by theirs.
/// The cubes a box splits over change the merge, not the score, so one count stands for them.
#[test]
fn every_hypercube_fragment_microkernel_reads_every_fp8_cache() {
    let forward = Forward::split_keys(HypercubeFragmentPartialAttentionRoutine);
    let eight_cubes = forward
        .settings()
        .into_iter()
        .filter(|settings| settings.cubes_along_keys.get() == 8);
    forward.check(forward.at(eight_cubes, &PROMPTS_WIDE_FP8));
}

/// Every microkernel setting the routine lists, on eight cubes a box, over an `e4m3` cache whose
/// first key draws every query's score far above the others', as a model's attention sink does:
/// the cube holding it hands the merge a max kept below its scores and a sum under the
/// probabilities' scale, which merge as any other pair.
#[test]
fn every_hypercube_fragment_microkernel_keeps_the_weight_beside_an_fp8_sink() {
    let forward = Forward::split_keys(HypercubeFragmentPartialAttentionRoutine);
    let eight_cubes = forward
        .settings()
        .into_iter()
        .filter(|settings| settings.cubes_along_keys.get() == 8);
    forward.check(forward.at(eight_cubes, &[PROMPT_SUNK_FP8]));
}

/// Every microkernel setting the routine lists, on eight cubes a box, over a cache quantized per
/// tensor at a model's head dim: each cube's partial output leaves under the values' scale, its
/// max and sum under none, so the merge reads them as any other.
#[test]
fn every_hypercube_fragment_microkernel_reads_a_cache_quantized_per_tensor() {
    let forward = Forward::split_keys(HypercubeFragmentPartialAttentionRoutine);
    let eight_cubes = forward
        .settings()
        .into_iter()
        .filter(|settings| settings.cubes_along_keys.get() == 8);
    forward.check(forward.at(eight_cubes, &PROMPTS_WIDE_PER_TENSOR));
}

/// Multi-head small-q verification (`seq_q = 7`, `group = 6`, `head_dim = 256`, `f16` and `e4m3`
/// KV) exercises turn-serialized single-plane fragment partial drains across all 6 GQA heads.
#[test]
fn multi_head_hypercube_fragment_matches_the_host_at_head_dim_256() {
    let forward = Forward::split_keys(HypercubeFragmentPartialAttentionRoutine);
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
        settings.cubes_along_keys.get() == 8 && settings.microkernel.cube.heads.get() > 1
    });
    forward.check(forward.at(multi_head, &[verify_f16, verify_fp8]));
}
