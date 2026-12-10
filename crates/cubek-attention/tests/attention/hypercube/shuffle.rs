//! The hypercubes of planes of shuffles: each box's keys cut across its cubes, the partials merged
//! by the box's last arrival, or by the split-keys merge launched after the partial routine.

use cubek_attention::kernels::{
    HypercubeLastArrivalShuffleAttentionRoutine, HypercubeShufflePartialAttentionRoutine,
};
use cubek_test_utils::ScopeChecker;

use crate::attention::{
    DECODE_BLIND_ROW_DISTANCE, DECODE_LENGTHS_DISTANCE, DECODE_WINDOWED, DECODE_WINDOWED_SINKS,
    DECODES, DECODES_DISTANCE, DECODES_SINKS, DECODES_WIDE_FP8, DECODES_WIDE_FP8_SINKS,
    DECODES_WIDE_PAGED_DISTANCE, DECODES_WIDE_PAGED_SINKS, DECODES_WIDE_PER_TENSOR, Forward,
};

/// The partial routine's lead, merged by a second launch, on every decode case.
#[test]
fn the_partial_routine_merged_matches_the_host() {
    let forward = Forward::split_keys(HypercubeShufflePartialAttentionRoutine::new());
    forward.check(forward.at_its_lead(&DECODES));
}

/// The last arrival's lead on every decode case.
#[test]
fn the_last_arrival_routine_matches_the_host() {
    let forward = Forward::new(HypercubeLastArrivalShuffleAttentionRoutine::new());
    forward.check(forward.at_its_lead(&DECODES));
}

/// Every setting of the split-keys partial and of the last arrival over a decode step of every FP8
/// cache: the planes widen the `e4m3` keys or values into the sum as they read them.
#[test]
fn every_hypercube_shuffle_setting_reads_every_fp8_cache() {
    let partial = Forward::split_keys(HypercubeShufflePartialAttentionRoutine::new());
    partial.check(partial.at_every_setting(&DECODES_WIDE_FP8));
    let last_arrival = Forward::new(HypercubeLastArrivalShuffleAttentionRoutine::new());
    last_arrival.check(last_arrival.at_every_setting(&DECODES_WIDE_FP8));
}

/// Every setting of the split-keys partial and of the last arrival over a decode step of a cache
/// quantized per tensor: each cube's partial output leaves under the values' scale, its max and
/// sum under none.
#[test]
fn every_hypercube_shuffle_setting_reads_a_cache_quantized_per_tensor() {
    let partial = Forward::split_keys(HypercubeShufflePartialAttentionRoutine::new());
    partial.check(partial.at_every_setting(&DECODES_WIDE_PER_TENSOR));
    let last_arrival = Forward::new(HypercubeLastArrivalShuffleAttentionRoutine::new());
    last_arrival.check(last_arrival.at_every_setting(&DECODES_WIDE_PER_TENSOR));
}

/// Every setting of the split-keys partial and of the last arrival over a decode step that sees
/// only the last few of its keys: the boxes whose keys it sees none of hold nothing to merge, and
/// the merge must leave the boxes that do as they are.
#[test]
fn every_hypercube_shuffle_setting_decodes_through_a_window() {
    let partial = Forward::split_keys(HypercubeShufflePartialAttentionRoutine::new());
    partial.check(partial.at_every_setting(&[DECODE_WINDOWED]));
    let last_arrival = Forward::new(HypercubeLastArrivalShuffleAttentionRoutine::new());
    last_arrival.check(last_arrival.at_every_setting(&[DECODE_WINDOWED]));
}

/// The partial routine's lead under a distance bias, its keys split across cubes and merged by a
/// second launch, on a decode step and through a window, and over a paged cache: each cube's
/// partial holds the bias of its own keys.
#[test]
fn the_partial_routine_merged_adds_a_distance_bias() {
    let forward = Forward::split_keys(HypercubeShufflePartialAttentionRoutine::new());
    forward.check(forward.at_its_lead(&DECODES_DISTANCE));
    forward.check(forward.at_its_lead(&DECODES_WIDE_PAGED_DISTANCE));
}

/// The last arrival's lead under a distance bias, on a decode step and through a window, and
/// over a paged cache.
#[test]
fn the_last_arrival_routine_adds_a_distance_bias() {
    let forward = Forward::new(HypercubeLastArrivalShuffleAttentionRoutine::new());
    forward.check(forward.at_its_lead(&DECODES_DISTANCE));
    forward.check(forward.at_its_lead(&DECODES_WIDE_PAGED_DISTANCE));
}

/// The partial routine's lead under a distance bias over sequences attending fewer keys than the
/// cache holds, each its own number, merged by a second launch.
#[test]
fn the_partial_routine_merged_adds_a_distance_bias_per_sequence_length() {
    let forward = Forward::split_keys(HypercubeShufflePartialAttentionRoutine::new());
    forward.check(forward.at_its_lead(&[DECODE_LENGTHS_DISTANCE]));
}

/// The last arrival's lead under a distance bias over sequences attending fewer keys than the
/// cache holds, each its own number.
#[test]
fn the_last_arrival_routine_adds_a_distance_bias_per_sequence_length() {
    let forward = Forward::new(HypercubeLastArrivalShuffleAttentionRoutine::new());
    forward.check(forward.at_its_lead(&[DECODE_LENGTHS_DISTANCE]));
}

/// A head that sees no key takes no bias: it writes zeros and the minimum logsumexp, merged by a
/// second launch.
#[test]
fn the_partial_routine_merged_biases_no_key_a_row_does_not_see() {
    let forward = Forward::split_keys(HypercubeShufflePartialAttentionRoutine::new());
    forward.check(forward.at_its_lead(&[DECODE_BLIND_ROW_DISTANCE]));
}

/// A head that sees no key takes no bias: it writes zeros and the minimum logsumexp.
#[test]
fn the_last_arrival_routine_biases_no_key_a_row_does_not_see() {
    let forward = Forward::new(HypercubeLastArrivalShuffleAttentionRoutine::new());
    forward.check(forward.at_its_lead(&[DECODE_BLIND_ROW_DISTANCE]));
}

/// The partial routine's lead, merged by a second launch, taking in a logit a head on every
/// decode case: no cube's partial takes it in, the merge does, once.
#[test]
fn the_partial_routine_merged_takes_in_sinks() {
    let forward = Forward::split_keys(HypercubeShufflePartialAttentionRoutine::new());
    forward.check(forward.at_its_lead(&DECODES_SINKS));
}

/// The last arrival's lead taking in a logit a head on every decode case: the box's last cube
/// takes it in, after the merge of every cube's slots.
#[test]
fn the_last_arrival_routine_takes_in_sinks() {
    let forward = Forward::new(HypercubeLastArrivalShuffleAttentionRoutine::new());
    forward.check(forward.at_its_lead(&DECODES_SINKS));
}

/// Every setting of the split-keys partial taking in a logit a head on a decode step, and through
/// a window whose boxes see no key: a box that merges nothing leaves its rows' logit alone.
#[test]
fn every_hypercube_shuffle_partial_setting_takes_in_sinks() {
    let partial = Forward::split_keys(HypercubeShufflePartialAttentionRoutine::new());
    partial.check(partial.at_every_setting(&[DECODE_WINDOWED_SINKS]));
    partial.check(partial.at_every_setting(&DECODES_WIDE_FP8_SINKS));
}

/// Every setting of the last arrival taking in a logit a head on a decode step, and through a
/// window whose boxes see no key.
#[test]
fn every_hypercube_last_arrival_setting_takes_in_sinks() {
    let last_arrival = Forward::new(HypercubeLastArrivalShuffleAttentionRoutine::new());
    last_arrival.check(last_arrival.at_every_setting(&[DECODE_WINDOWED_SINKS]));
    last_arrival.check(last_arrival.at_every_setting(&DECODES_WIDE_FP8_SINKS));
}

/// Both merges taking in a logit a head over a paged cache, `f16` and `e4m3`.
#[test]
fn the_hypercube_shuffle_routines_take_in_sinks_over_a_paged_cache() {
    let partial = Forward::split_keys(HypercubeShufflePartialAttentionRoutine::new());
    partial.check(partial.at_its_lead(&DECODES_WIDE_PAGED_SINKS));
    let last_arrival = Forward::new(HypercubeLastArrivalShuffleAttentionRoutine::new());
    last_arrival.check(last_arrival.at_its_lead(&DECODES_WIDE_PAGED_SINKS));
}
