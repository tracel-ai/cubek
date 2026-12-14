//! The hypercubes of planes of shuffles: each box's keys cut across its cubes, the partials merged
//! by the box's last arrival, or by the split-keys merge launched after the partial routine.

use cubek_attention::AttentionKernel;
use cubek_test_utils::ScopeChecker;

use crate::attention::{
    DECODE, DECODE_WINDOWED, DECODE_WINDOWED_LONG, DECODE_WINDOWED_LONG_PAGED,
    DECODE_WINDOWED_TINY_LONG, DECODES, DECODES_DISTANCE, DECODES_SINKS, DECODES_WIDE_FP8,
    DECODES_WIDE_PAGED_DISTANCE, DECODES_WIDE_PER_TENSOR, DECODES_WIDE_SINKS,
    DECODES_WINDOWED_LONG_DISTANCE, DECODES_WINDOWED_LONG_SINKS, Forward,
};

/// The partial routine's lead, merged by a second launch, on every decode case.
#[test]
fn the_partial_routine_merged_matches_the_host() {
    let forward = Forward::new(AttentionKernel::HypercubeShufflePartial);
    forward.check(forward.at_its_lead(&DECODES));
}

/// The last arrival's lead on every decode case.
#[test]
fn the_last_arrival_routine_matches_the_host() {
    let forward = Forward::new(AttentionKernel::HypercubeLastArrivalShuffle);
    forward.check(forward.at_its_lead(&DECODES));
}

/// Two launches of the last arrival's lead on one workspace each match the host: the first leaves
/// the counters its cubes arrive at as it found them, at zero.
#[test]
fn two_launches_on_one_workspace_agree() {
    let forward = Forward::on_one_workspace(AttentionKernel::HypercubeLastArrivalShuffle, 2);
    forward.check(forward.at_its_lead(&[DECODE]));
}

/// Every setting of the split-keys partial over a decode step of every FP8 cache: the planes widen
/// the `e4m3` keys or values into the sum as they read them.
#[test]
fn every_partial_setting_reads_every_fp8_cache() {
    let forward = Forward::new(AttentionKernel::HypercubeShufflePartial);
    forward.check(forward.at_every_setting(&DECODES_WIDE_FP8));
}

/// Every setting of the last arrival over a decode step of every FP8 cache.
#[test]
fn every_last_arrival_setting_reads_every_fp8_cache() {
    let forward = Forward::new(AttentionKernel::HypercubeLastArrivalShuffle);
    forward.check(forward.at_every_setting(&DECODES_WIDE_FP8));
}

/// Every setting of the split-keys partial over a decode step of a cache quantized per tensor:
/// each cube's partial output leaves under the values' scale, its max and sum under none.
#[test]
fn every_partial_setting_reads_a_cache_quantized_per_tensor() {
    let forward = Forward::new(AttentionKernel::HypercubeShufflePartial);
    forward.check(forward.at_every_setting(&DECODES_WIDE_PER_TENSOR));
}

/// Every setting of the last arrival over a decode step of a cache quantized per tensor.
#[test]
fn every_last_arrival_setting_reads_a_cache_quantized_per_tensor() {
    let forward = Forward::new(AttentionKernel::HypercubeLastArrivalShuffle);
    forward.check(forward.at_every_setting(&DECODES_WIDE_PER_TENSOR));
}

/// Every setting of the split-keys partial over a decode step that sees only the last few of its
/// keys: the boxes whose keys it sees none of hold nothing to merge, and the merge must leave the
/// boxes that do as they are.
#[test]
fn every_partial_setting_decodes_through_a_window() {
    let cases = [
        DECODE_WINDOWED_LONG,
        DECODE_WINDOWED_LONG_PAGED,
        DECODE_WINDOWED_TINY_LONG,
    ];
    let forward = Forward::new(AttentionKernel::HypercubeShufflePartial);
    forward.check(forward.at_its_lead(&cases));
    forward.check(forward.at_every_setting(&[DECODE_WINDOWED]));
}

/// Every setting of the last arrival over a decode step that sees only the last few of its keys.
#[test]
fn every_last_arrival_setting_decodes_through_a_window() {
    let cases = [
        DECODE_WINDOWED_LONG,
        DECODE_WINDOWED_LONG_PAGED,
        DECODE_WINDOWED_TINY_LONG,
    ];
    let forward = Forward::new(AttentionKernel::HypercubeLastArrivalShuffle);
    forward.check(forward.at_its_lead(&cases));
    forward.check(forward.at_every_setting(&[DECODE_WINDOWED]));
}

/// The partial routine's lead under a distance bias, its keys split across cubes and merged by a
/// second launch, on a decode step and through a window, and over a paged cache: each cube's
/// partial holds the bias of its own keys.
#[test]
fn the_partial_routine_merged_adds_a_distance_bias() {
    let forward = Forward::new(AttentionKernel::HypercubeShufflePartial);
    forward.check(forward.at_its_lead(&DECODES_DISTANCE));
    forward.check(forward.at_its_lead(&DECODES_WIDE_PAGED_DISTANCE));
    forward.check(forward.at_its_lead(&DECODES_WINDOWED_LONG_DISTANCE));
}

/// The last arrival's lead under a distance bias, on a decode step and through a window, and
/// over a paged cache.
#[test]
fn the_last_arrival_routine_adds_a_distance_bias() {
    let forward = Forward::new(AttentionKernel::HypercubeLastArrivalShuffle);
    forward.check(forward.at_its_lead(&DECODES_DISTANCE));
    forward.check(forward.at_its_lead(&DECODES_WIDE_PAGED_DISTANCE));
    forward.check(forward.at_its_lead(&DECODES_WINDOWED_LONG_DISTANCE));
}

/// The partial routine's lead with sinks, on a decode step and through a window, over paged and
/// listed caches too: the second launch takes each query's sink in once.
#[test]
fn the_partial_routine_merged_takes_in_sinks() {
    let forward = Forward::new(AttentionKernel::HypercubeShufflePartial);
    let cases = [DECODES_SINKS.as_slice(), &DECODES_WIDE_SINKS].concat();
    forward.check(forward.at_its_lead(&cases));
    forward.assert_a_negligible_sink_changes_no_bit(&[DECODE]);
    forward.check(forward.at_its_lead(&DECODES_WINDOWED_LONG_SINKS));
}

/// The last arrival's lead with sinks: the last cube of a box takes each query's in once.
#[test]
fn the_last_arrival_routine_takes_in_sinks() {
    let forward = Forward::new(AttentionKernel::HypercubeLastArrivalShuffle);
    let cases = [DECODES_SINKS.as_slice(), &DECODES_WIDE_SINKS].concat();
    forward.check(forward.at_its_lead(&cases));
    forward.assert_a_negligible_sink_changes_no_bit(&[DECODE]);
    forward.check(forward.at_its_lead(&DECODES_WINDOWED_LONG_SINKS));
}
