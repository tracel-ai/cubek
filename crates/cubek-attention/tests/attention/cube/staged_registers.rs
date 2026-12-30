//! The cube staged registers routine: a cube's units contracting the stages it fills in their
//! registers.

use core::num::NonZeroUsize;
use cubecl::tile::stage::Pipelining;
use cubek_attention::{AttentionKernel, CubeStagedRegistersAttentionRoutineSettings};
use cubek_microkernel::dual_contract::cube::CubeStagedRegistersDualContractMicrokernelSettings;
use cubek_std::band::{BandAnchor as QueryPlacement, BandVisibility as AttentionVisibility};
use cubek_test_utils::ScopeChecker;

use crate::attention::{
    AttentionCase, DECODE_WINDOWED_LONG_PAGED, DECODES, DECODES_WIDE_PAGED,
    DECODES_WINDOWED_LONG_DISTANCE, Forward, LOOKAHEAD_BESIDE_A_MASK, LOOKAHEAD_OVER_UNEQUAL_RUNS,
    LOOKAHEADS, PROMPT, PROMPT_HEAD_DIM_256, PROMPT_MASKED, PROMPT_PAGED_F32, PROMPT_SUNK_FP8,
    PROMPT_WIDE, PROMPT_WINDOWED_FIRST_LONG, PROMPT_WINDOWED_LONG, PROMPT_WINDOWED_LONG_PAGED,
    PROMPTS, PROMPTS_DISTANCE, PROMPTS_WIDE_FP8, PROMPTS_WIDE_PAGED, PROMPTS_WIDE_PAGED_DISTANCE,
    PROMPTS_WIDE_PAGED_FP8, PROMPTS_WIDE_PER_TENSOR, PROMPTS_WINDOWED_LONG_DISTANCE,
};

fn forward() -> Forward {
    Forward::new(AttentionKernel::CubeStagedRegisters)
}

/// The lead with its microkernel's knobs changed by `change`.
fn lead_with(
    change: impl FnOnce(&mut CubeStagedRegistersDualContractMicrokernelSettings),
) -> CubeStagedRegistersAttentionRoutineSettings {
    let mut settings = CubeStagedRegistersAttentionRoutineSettings::DEFAULT;
    change(&mut settings.microkernel);
    settings
}

/// Stages waiting behind the one the units take, over several whole stages and past the last one:
/// the units meet inside each stage while the next one fills.
#[test]
fn stages_in_flight_match_the_host() {
    let forward = forward();
    let settings = [Pipelining::DOUBLE, Pipelining::TRIPLE]
        .map(|pipelining| lead_with(|microkernel| microkernel.pipelining = pipelining));
    let cases = [(32, 160), (37, 169)].map(|(seq_q, seq_kv)| AttentionCase {
        seq_q,
        seq_kv,
        ..PROMPT
    });
    forward.check(forward.at(settings, &cases));
}

/// Two planes along one head's queries, the second past the last of them in one case.
#[test]
fn planes_along_the_queries_match_the_host() {
    let forward = forward();
    let settings = lead_with(|microkernel| {
        microkernel.heads = NonZeroUsize::new(2).unwrap();
        microkernel.planes_along_queries = NonZeroUsize::new(2).unwrap();
    });
    let cases = [21, 61].map(|seq_q| AttentionCase {
        seq_q,
        seq_kv: 73,
        ..PROMPT
    });
    forward.check(forward.at([settings], &cases));
}

/// Head and value dims no split of the settings divides, each split narrowed to one that does.
#[test]
fn dims_the_splits_do_not_divide_match_the_host() {
    let forward = forward();
    let case = AttentionCase {
        head_dim: 36,
        val_dim: 20,
        ..PROMPT
    };
    forward.check(forward.at_every_setting(&[case]));
}

/// Every setting on every small prompt and decode case: the cube's box overhangs their queries,
/// their heads and their keys.
#[test]
fn every_setting_matches_the_host_on_a_box_past_the_problem() {
    let forward = forward();
    forward.check(forward.at_every_setting(&PROMPTS));
    forward.check(forward.at_every_setting(&DECODES));
}

/// Every setting at a model's head dim, where no box divides the queries or the keys.
#[test]
fn every_setting_matches_the_host_at_a_head_dim_of_128() {
    let forward = forward();
    forward.check(forward.at_every_setting(&[PROMPT_WIDE]));
}

/// The lead at a head dim of 256, whose rows a unit sums the widest run of.
#[test]
fn the_lead_matches_the_host_at_a_head_dim_of_256() {
    let forward = forward();
    forward.check(forward.at_its_lead(&[PROMPT_HEAD_DIM_256]));
}

/// Every setting over every FP8 cache, each side's codes decoded as its stage fills.
#[test]
fn every_setting_reads_every_fp8_cache() {
    let forward = forward();
    forward.check(forward.at_every_setting(&PROMPTS_WIDE_FP8));
}

/// Every setting over paged FP8 caches: `f16` and `bf16` queries, per-tensor scales, sequences of
/// their own lengths and pages no stage divides.
#[test]
fn every_setting_reads_every_paged_fp8_cache() {
    let forward = forward();
    forward.check(forward.at_every_setting(&PROMPTS_WIDE_PAGED_FP8));
}

/// The lead over paged float caches, `f16` and `f32`, and over the paged caches of a decode step.
#[test]
fn the_lead_reads_a_paged_cache() {
    let forward = forward();
    forward.check(forward.at_its_lead(&PROMPTS_WIDE_PAGED));
    forward.check(forward.at_its_lead(&[PROMPT_PAGED_F32]));
    forward.check(forward.at_its_lead(&DECODES_WIDE_PAGED));
}

/// Every setting beside a sink: the keys under it keep the weight the softmax's sum counts.
#[test]
fn every_setting_keeps_the_weight_beside_a_sink() {
    let forward = forward();
    forward.check(forward.at_every_setting(&[PROMPT_SUNK_FP8]));
}

/// Every setting over a cache quantized per tensor: the score is read under the keys' scale and
/// the output drains under the values'.
#[test]
fn every_setting_reads_a_cache_quantized_per_tensor() {
    let forward = forward();
    forward.check(forward.at_every_setting(&PROMPTS_WIDE_PER_TENSOR));
}

/// Every setting where every query sees every key, over whole stages and past the last one.
#[test]
fn every_setting_matches_the_host_with_every_key_attended() {
    let forward = forward();
    let cases = [(32, 64), (21, 73)].map(|(seq_q, seq_kv)| AttentionCase {
        seq_q,
        seq_kv,
        visibility: AttentionVisibility::All,
        ..PROMPT
    });
    forward.check(forward.at_every_setting(&cases));
}

/// Every setting under a window whose edges fall inside a stage, and the lead under windows far
/// into a long cache, whole and in pages.
#[test]
fn a_window_matches_the_host() {
    let forward = forward();
    let case = AttentionCase {
        seq_q: 37,
        seq_kv: 97,
        visibility: AttentionVisibility::Window {
            anchor: QueryPlacement::Last,
            window_count: NonZeroUsize::new(29).unwrap(),
        },
        ..PROMPT
    };
    forward.check(forward.at_every_setting(&[case]));
    forward.check(forward.at_its_lead(&[
        DECODE_WINDOWED_LONG_PAGED,
        PROMPT_WINDOWED_LONG,
        PROMPT_WINDOWED_LONG_PAGED,
        PROMPT_WINDOWED_FIRST_LONG,
    ]));
}

/// Every setting under a mask that differs from head to head and hides keys of every stage.
#[test]
fn a_mask_matches_the_host() {
    let forward = forward();
    let case = AttentionCase {
        seq_q: 37,
        seq_kv: 97,
        ..PROMPT_MASKED
    };
    forward.check(forward.at_every_setting(&[case]));
}

/// The lead under a distance bias, causal, placed first, windowed and over a paged cache.
#[test]
fn the_lead_adds_a_distance_bias() {
    let forward = forward();
    forward.check(forward.at_its_lead(&PROMPTS_DISTANCE));
    forward.check(forward.at_its_lead(&PROMPTS_WINDOWED_LONG_DISTANCE));
    forward.check(forward.at_its_lead(&DECODES_WINDOWED_LONG_DISTANCE));
    forward.check(forward.at_its_lead(&PROMPTS_WIDE_PAGED_DISTANCE));
}

/// Every setting under a lookahead at the edges of its boxes, and beside a mask.
#[test]
fn every_setting_sees_its_lookahead() {
    let forward = forward();
    forward.check(forward.at_every_setting(&LOOKAHEADS));
    forward.check(forward.at_every_setting(&[LOOKAHEAD_BESIDE_A_MASK]));
}

/// The lead under a lookahead over queries lying end to end, in runs of one length and of several.
#[test]
fn the_lead_sees_its_lookahead_over_queries_end_to_end() {
    let forward = forward();
    let end_to_end = LOOKAHEADS.map(|case| AttentionCase {
        end_to_end: true,
        ..case
    });
    forward.check(forward.at_its_lead(&end_to_end));
    forward.check(forward.at_its_lead(&[LOOKAHEAD_OVER_UNEQUAL_RUNS]));
}
