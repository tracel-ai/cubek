//! The hypercubes of planes of shuffles: each box's keys cut across its cubes, the partials merged
//! by the box's last arrival, or by the split-keys merge launched after the partial routine.

use core::num::NonZeroUsize;
use cubek_attention::{
    AttentionKernel, AttentionRoutineSettings, HypercubeShuffleAttentionRoutineSettings,
};
use cubek_microkernel::attention::cube::CubeUnstagedAttentionMicrokernelSettings;
use cubek_microkernel::attention::hypercube::HypercubeUnstagedAttentionMicrokernelSettings;
use cubek_microkernel::attention::plane::PlaneShuffleAttentionMicrokernelSettings;
use cubek_test_utils::ScopeChecker;

use crate::attention::{
    DECODE, DECODE_HEAD_DIM_512, DECODE_HEAD_DIM_512_FP8, DECODE_WINDOWED, DECODE_WINDOWED_LONG,
    DECODE_WINDOWED_LONG_PAGED, DECODE_WINDOWED_TINY_LONG, DECODES, DECODES_DISTANCE,
    DECODES_WIDE_FP8, DECODES_WIDE_PAGED_DISTANCE, DECODES_WIDE_PER_TENSOR,
    DECODES_WINDOWED_LONG_DISTANCE, Forward,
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

/// Full-plane (`units_per_key = 32`, `seq_q = 4`) hypercube shuffle matches the host at
/// `head_dim = val_dim = 512, kv_heads = 2, heads = 16` (`bf16` Q, paged `e4m3` KV).
#[test]
fn full_plane_head_dim_512_decode_matches_the_host() {
    let forward = Forward::new(AttentionKernel::HypercubeShufflePartial);
    let lead = HypercubeShuffleAttentionRoutineSettings::DEFAULT;
    let settings = [(1usize, 2usize), (2, 2), (2, 4)].map(|(planes, keys_in_flight)| {
        AttentionRoutineSettings::HypercubeShufflePartial(
            HypercubeShuffleAttentionRoutineSettings {
                microkernel: HypercubeUnstagedAttentionMicrokernelSettings {
                    cube: CubeUnstagedAttentionMicrokernelSettings {
                        plane: PlaneShuffleAttentionMicrokernelSettings {
                            seq_q: NonZeroUsize::new(4).unwrap(),
                            units_per_key: NonZeroUsize::new(32).unwrap(),
                            keys_in_flight: NonZeroUsize::new(keys_in_flight).unwrap(),
                        },
                        planes_along_keys: NonZeroUsize::new(planes).unwrap(),
                        ..lead.microkernel.cube
                    },
                },
                cubes_along_keys: NonZeroUsize::new(16).unwrap(),
            },
        )
    });
    forward.check(forward.at(settings, &[DECODE_HEAD_DIM_512, DECODE_HEAD_DIM_512_FP8]));
}
