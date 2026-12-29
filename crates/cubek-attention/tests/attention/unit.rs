//! The unit routine: each unit a box of one head's queries over every key it sees.

use cubek_attention::AttentionKernel;
use cubek_test_utils::ScopeChecker;

use crate::attention::{
    AttentionCase, DECODE, DECODE_WINDOWED, DECODES, DECODES_DISTANCE,
    DECODES_WINDOWED_LONG_DISTANCE, Forward, LOOKAHEADS, PER_TENSOR, PROMPT,
    PROMPT_LOOKING_NOWHERE, PROMPTS, PROMPTS_DISTANCE, PROMPTS_WINDOWED_LONG_DISTANCE,
};
use core::num::NonZeroUsize;
use cubek_std::band::{BandAnchor as QueryPlacement, BandVisibility as AttentionVisibility};

/// The unit routine's lead on every prompt and decode case.
#[test]
fn the_unit_routine_matches_the_host() {
    let forward = Forward::new(AttentionKernel::Unit);
    let cases = [PROMPTS.as_slice(), DECODES.as_slice()].concat();
    forward.check(forward.at_its_lead(&cases));
}

/// The unit routine's lead over an `f16` cache quantized per tensor, at a prompt and a decode
/// step: its register sums apply each side's scale as they read it.
#[test]
fn the_unit_routine_reads_a_cache_quantized_per_tensor() {
    let forward = Forward::new(AttentionKernel::Unit);
    let scaled = [PROMPT, DECODE].map(|case| AttentionCase {
        scales: Some(PER_TENSOR),
        ..case
    });
    forward.check(forward.at_its_lead(&scaled));
}

/// The unit routine's lead under a distance bias, at every prompt and decode placement: the bias
/// enters each seen score before the softmax, so the logsumexp holds it too.
#[test]
fn the_unit_routine_adds_a_distance_bias() {
    let forward = Forward::new(AttentionKernel::Unit);
    let cases = [PROMPTS_DISTANCE.as_slice(), DECODES_DISTANCE.as_slice()].concat();
    forward.check(forward.at_its_lead(&cases));
    forward.check(forward.at_its_lead(&PROMPTS_WINDOWED_LONG_DISTANCE));
    forward.check(forward.at_its_lead(&DECODES_WINDOWED_LONG_DISTANCE));
}

/// The unit routine over sliding-window cases with non-zero walk start.
#[test]
fn the_unit_routine_matches_sliding_windows() {
    let forward = Forward::new(AttentionKernel::Unit);
    let windowed_last = AttentionCase {
        seq_q: 19,
        seq_kv: 137,
        visibility: AttentionVisibility::Window {
            window_count: NonZeroUsize::new(29).unwrap(),
            anchor: QueryPlacement::Last,
        },
        ..PROMPT
    };
    let windowed_first = AttentionCase {
        visibility: AttentionVisibility::Window {
            window_count: NonZeroUsize::new(29).unwrap(),
            anchor: QueryPlacement::First,
        },
        ..windowed_last
    };
    forward.check(forward.at_its_lead(&[DECODE_WINDOWED, windowed_last, windowed_first]));
}

/// The routine's lead under a lookahead, at the edges of its boxes.
#[test]
fn the_unit_routine_sees_its_lookahead() {
    let forward = Forward::new(AttentionKernel::Unit);
    forward.check(forward.at_its_lead(&LOOKAHEADS));
}

#[test]
fn a_lookahead_of_zeros_is_plain_causal() {
    let forward = Forward::new(AttentionKernel::Unit);
    forward.check(forward.at_its_lead(&[PROMPT_LOOKING_NOWHERE]));
}
