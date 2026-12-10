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
