//! The unit routine: each unit a box of one head's queries over every key it sees.

use cubek_attention::kernels::UnitAttentionRoutine;
use cubek_test_utils::ScopeChecker;

use crate::attention::{
    AttentionCase, DECODE, DECODE_BLIND_ROW_DISTANCE, DECODE_LENGTHS_DISTANCE, DECODE_SINKS,
    DECODES, DECODES_DISTANCE, DECODES_SINKS, Forward, PER_TENSOR, PROMPT,
    PROMPT_BLIND_ROW_DISTANCE, PROMPT_LENGTHS_DISTANCE, PROMPT_SINKS, PROMPTS, PROMPTS_DISTANCE,
    PROMPTS_SINKS,
};

/// The unit routine's lead on every prompt and decode case.
#[test]
fn the_unit_routine_matches_the_host() {
    let forward = Forward::new(UnitAttentionRoutine);
    let cases = [PROMPTS.as_slice(), DECODES.as_slice()].concat();
    forward.check(forward.at_its_lead(&cases));
}

/// The unit routine's lead over an `f16` cache quantized per tensor, at a prompt and a decode
/// step: its register sums apply each side's scale as they read it.
#[test]
fn the_unit_routine_reads_a_cache_quantized_per_tensor() {
    let forward = Forward::new(UnitAttentionRoutine);
    let scaled = [PROMPT, DECODE].map(|case| AttentionCase {
        scales: Some(PER_TENSOR),
        ..case
    });
    forward.check(forward.at_its_lead(&scaled));
}

/// The unit routine's lead under a distance bias, at every prompt and decode placement: the
/// bias enters each seen score before the softmax, so the logsumexp holds it too.
#[test]
fn the_unit_routine_adds_a_distance_bias() {
    let forward = Forward::new(UnitAttentionRoutine);
    let cases = [PROMPTS_DISTANCE.as_slice(), DECODES_DISTANCE.as_slice()].concat();
    forward.check(forward.at_its_lead(&cases));
}

/// A row that sees no key takes no bias: it writes zeros and the minimum logsumexp.
#[test]
fn the_unit_routine_biases_no_key_a_row_does_not_see() {
    let forward = Forward::new(UnitAttentionRoutine);
    forward.check(forward.at_its_lead(&[PROMPT_BLIND_ROW_DISTANCE, DECODE_BLIND_ROW_DISTANCE]));
}

/// The unit routine's lead under a distance bias over sequences attending fewer keys than the
/// cache holds, each its own number: the bias is counted from each sequence's own end.
#[test]
fn the_unit_routine_adds_a_distance_bias_per_sequence_length() {
    let forward = Forward::new(UnitAttentionRoutine);
    forward.check(forward.at_its_lead(&[PROMPT_LENGTHS_DISTANCE, DECODE_LENGTHS_DISTANCE]));
}

/// The unit routine's lead taking in a logit with no value a row, at every prompt and decode
/// case: one a row and one a head, a logit under and over every score, a row that sees no key,
/// and a logit beside a mask and a distance bias. The logsumexp holds the logit too.
#[test]
fn the_unit_routine_takes_in_sinks() {
    let forward = Forward::new(UnitAttentionRoutine);
    let cases = [PROMPTS_SINKS.as_slice(), DECODES_SINKS.as_slice()].concat();
    forward.check(forward.at_its_lead(&cases));
}

/// Every unit setting taking in a logit a row: a unit holding several rows reads each its own.
#[test]
fn every_unit_setting_takes_in_sinks() {
    let forward = Forward::new(UnitAttentionRoutine);
    forward.check(forward.at_every_setting(&[PROMPT_SINKS, DECODE_SINKS]));
}
