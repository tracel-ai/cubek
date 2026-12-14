//! The unit routine: each unit a box of one head's queries over every key it sees.

use cubek_attention::AttentionKernel;
use cubek_test_utils::ScopeChecker;

use crate::attention::{
    AttentionCase, DECODE, DECODES, DECODES_DISTANCE, DECODES_SINKS, DECODES_WIDE_SINKS, Forward,
    PER_TENSOR, PROMPT, PROMPTS, PROMPTS_DISTANCE, PROMPTS_SINKS, PROMPTS_WIDE_SINKS,
};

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
}

/// The unit routine's lead with sinks, at every prompt and decode case, over paged and listed
/// caches too.
#[test]
fn the_unit_routine_takes_in_sinks() {
    let forward = Forward::new(AttentionKernel::Unit);
    let cases = [
        PROMPTS_SINKS.as_slice(),
        &DECODES_SINKS,
        &PROMPTS_WIDE_SINKS,
        &DECODES_WIDE_SINKS,
    ]
    .concat();
    forward.check(forward.at_its_lead(&cases));
    forward.assert_a_negligible_sink_changes_no_bit(&[PROMPT, DECODE]);
}
