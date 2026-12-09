//! The hypercubes of planes of shuffles: each box's keys cut across its cubes, the partials merged
//! by the box's last arrival, or by the split-keys merge launched after the partial routine.

use cubek_attention::kernels::{
    HypercubeLastArrivalShuffleAttentionRoutine, HypercubeShufflePartialAttentionRoutine,
};
use cubek_test_utils::ScopeChecker;

use crate::attention::{
    DECODE_BLIND_ROW_DISTANCE, DECODE_LENGTHS_DISTANCE, DECODE_WINDOWED, DECODES, DECODES_DISTANCE,
    DECODES_WIDE_FP8, DECODES_WIDE_PAGED_DISTANCE, DECODES_WIDE_PER_TENSOR, Forward,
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
