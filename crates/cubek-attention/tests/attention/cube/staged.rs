//! The cube staged routine: a cube's planes of fragments contracting the stages it fills.

use core::num::NonZeroUsize;
use cubecl::tile::stage::Pipelining;
use cubek_attention::{
    AttentionKernel, AttentionRoutineSettings, CubeStagedAttentionRoutineSettings,
};
use cubek_microkernel::dual_contract::CacheLines;
use cubek_microkernel::dual_contract::cube::CubeStagedDualContractMicrokernelSettings;
use cubek_microkernel::dual_contract::plane::{
    LhsHolder, PlaneFragmentDualContractMicrokernelSettings,
};
use cubek_std::microkernel::StageLayout;
use cubek_test_utils::ScopeChecker;

use crate::attention::{
    AttentionCase, DECODE_WINDOWED_LONG, DECODES_WINDOWED_LONG_DISTANCE, Forward,
    LOOKAHEAD_BESIDE_A_DISTANCE_BIAS, LOOKAHEAD_BESIDE_A_MASK, LOOKAHEAD_IN_ONE_ROW,
    LOOKAHEAD_OVER_UNEQUAL_RUNS, LOOKAHEADS, PROMPT, PROMPT_HEAD_DIM_256, PROMPT_HEAD_DIM_512,
    PROMPT_MASKED, PROMPT_PAGED_F32, PROMPT_SUNK_FP8, PROMPT_WIDE, PROMPT_WIDE_FP8_KEYS_PER_TENSOR,
    PROMPT_WINDOWED_FIRST_LONG, PROMPT_WINDOWED_LONG, PROMPT_WINDOWED_LONG_PAGED, PROMPTS,
    PROMPTS_DISTANCE, PROMPTS_HEAD_DIM_256_PAGED, PROMPTS_WIDE_FP8, PROMPTS_WIDE_PAGED,
    PROMPTS_WIDE_PAGED_DISTANCE, PROMPTS_WIDE_PAGED_FP8, PROMPTS_WIDE_PER_TENSOR,
    PROMPTS_WINDOWED_LONG_DISTANCE,
};
use cubek_std::band::{BandAnchor as QueryPlacement, BandVisibility as AttentionVisibility};

/// The cube staged routine's lead on every prompt case.
#[test]
fn the_cube_staged_routine_matches_the_host() {
    let forward = Forward::new(AttentionKernel::CubeStaged);
    forward.check(forward.at_its_lead(&PROMPTS));
}

/// Planes that split the same rows' keys merge their state before they write it.
#[test]
fn planes_splitting_the_keys_match_the_host() {
    let forward = Forward::new(AttentionKernel::CubeStaged);
    let split = forward
        .settings()
        .into_iter()
        .filter(|settings| {
            matches!(settings, AttentionRoutineSettings::CubeStaged(settings)
                if settings.microkernel.planes_along_keys.get() > 1)
        })
        .take(1);
    forward.check(forward.at(split, &[PROMPT]));
}

/// The lead's box in swizzled stages at a model's head dim. Where the device offers no manual
/// `mma` the routine lists no swizzled stage: its cmma fragments read the stage padded, which
/// this checks against the host.
#[test]
fn a_swizzled_stage_matches_the_host() {
    let forward = Forward::new(AttentionKernel::CubeStaged);
    let swizzled = forward
        .settings()
        .into_iter()
        .take(1)
        .filter_map(|lead| match lead {
            AttentionRoutineSettings::CubeStaged(lead) => Some(lead),
            _ => None,
        })
        .map(|lead| CubeStagedAttentionRoutineSettings {
            microkernel: CubeStagedDualContractMicrokernelSettings {
                layout: StageLayout::SwizzledBlocks,
                ..lead.microkernel
            },
            ..lead
        });
    forward.check(forward.at(swizzled, &[PROMPT_WIDE]));
}

/// Planes holding their query in registers: one plane along the queries and several, over one and
/// several key fragments a step, with the next stage in a second slot and waiting in registers, the
/// values staged as they are stored and along the keys. A device that keeps no score in fragments,
/// or whose shared memory does not hold the stages, declines.
fn held_queries() -> [CubeStagedAttentionRoutineSettings; 5] {
    let through_registers = Pipelining::DOUBLE;
    [
        (1, 1, 1, Pipelining::SINGLE, CacheLines::AsStored),
        (2, 2, 1, Pipelining::DOUBLE, CacheLines::AsStored),
        (6, 4, 1, through_registers, CacheLines::AlongSteps),
        (6, 4, 1, Pipelining::DOUBLE, CacheLines::AlongSteps),
        (2, 4, 2, Pipelining::SINGLE, CacheLines::AlongSteps),
    ]
    .map(|(heads, planes, keys, ring, values)| {
        let lead = CubeStagedAttentionRoutineSettings::DEFAULT;
        CubeStagedAttentionRoutineSettings {
            microkernel: CubeStagedDualContractMicrokernelSettings {
                plane: PlaneFragmentDualContractMicrokernelSettings::fragments(1, keys)
                    .querying(LhsHolder::Registers)
                    .along(values),
                heads: NonZeroUsize::new(heads).unwrap(),
                planes_along_queries: NonZeroUsize::new(planes).unwrap(),
                pipelining: ring,
                layout: StageLayout::PaddedRows,
                ..lead.microkernel
            },
            ..lead
        }
    })
}

/// A held query reads its values from global memory once, past the last query a box cuts, and
/// casts them as they load beside `e4m3` keys, the probabilities cast to `e4m3` values' own.
#[test]
fn a_query_held_in_registers_matches_the_host() {
    let forward = Forward::new(AttentionKernel::CubeStaged);
    forward.check(forward.at(held_queries(), &[PROMPT_WIDE, PROMPT_HEAD_DIM_256]));
    forward.check(forward.at(held_queries(), &PROMPTS_WIDE_FP8));
}

/// Values staged along the keys beside a query staged with them.
#[test]
fn values_along_the_keys_beside_a_staged_query_match_the_host() {
    let forward = Forward::new(AttentionKernel::CubeStaged);
    let lead = CubeStagedAttentionRoutineSettings::DEFAULT;
    let along_keys = CubeStagedAttentionRoutineSettings {
        microkernel: CubeStagedDualContractMicrokernelSettings {
            plane: PlaneFragmentDualContractMicrokernelSettings::fragments(1, 1)
                .along(CacheLines::AlongSteps),
            layout: StageLayout::PaddedRows,
            ..lead.microkernel
        },
        ..lead
    };
    forward.check(forward.at([along_keys], &[PROMPT_WIDE]));
    forward.check(forward.at([along_keys], &PROMPTS_WIDE_FP8));
}

/// A held query over a cache in pages, `f16` and `e4m3`: a stage fills from the page its table
/// names, each side in the lines it is staged along.
#[test]
fn a_query_held_in_registers_reads_a_paged_cache() {
    let forward = Forward::new(AttentionKernel::CubeStaged);
    forward.check(forward.at(held_queries(), &PROMPTS_WIDE_PAGED));
    forward.check(forward.at(held_queries(), &PROMPTS_HEAD_DIM_256_PAGED));
}

/// The cube staged routine's lead over a cache in pages.
#[test]
fn the_cube_staged_routine_reads_a_paged_cache() {
    let forward = Forward::new(AttentionKernel::CubeStaged);
    forward.check(forward.at_its_lead(&PROMPTS_WIDE_PAGED));
}

/// Every setting the routine lists over paged FP8 caches (`f16` and `bf16` queries, full and mixed
/// `e4m3` KV, per-tensor scales, non-power-of-two lengths and page sizes).
#[test]
fn every_cube_staged_setting_reads_every_paged_fp8_cache() {
    let forward = Forward::new(AttentionKernel::CubeStaged);
    forward.check(forward.at_every_setting(&PROMPTS_WIDE_PAGED_FP8));
}

/// The cube staged routine's lead over a paged `f32` cache (exercising `f32 -> tf32` where no
/// exact `f32` matrix instruction is offered).
#[test]
fn the_cube_staged_routine_reads_a_paged_f32_cache() {
    let forward = Forward::new(AttentionKernel::CubeStaged);
    forward.check(forward.at_its_lead(&[PROMPT_PAGED_F32]));
}

/// Every setting the routine lists at a head dim of 256, where the output's rows a correction
/// scales run sixteen fragments wide: a setting whose stages the device's shared memory does not
/// hold declines.
#[test]
fn every_cube_staged_setting_matches_the_host_at_a_head_dim_of_256() {
    let forward = Forward::new(AttentionKernel::CubeStaged);
    forward.check(forward.at_every_setting(&[PROMPT_HEAD_DIM_256]));
}

/// Every setting the routine lists, the copy engine's among them, at a model's head dim: the
/// query's and the stages' layouts, the rings and the run of score fragments the value reads are
/// each a different kernel.
#[test]
fn every_cube_staged_setting_matches_the_host_at_a_head_dim_of_128() {
    let forward = Forward::new(AttentionKernel::CubeStaged);
    forward.check(forward.at_every_setting(&[PROMPT_WIDE]));
}

/// Every setting the routine lists over every FP8 cache at a model's head dim: the score on the
/// device's FP8 instruction, the `f16` query converted ahead, and `e4m3` values multiplied on it
/// beside the probabilities cast to `e4m3`, or widened to the query's element by their stage.
#[test]
fn every_cube_staged_setting_reads_every_fp8_cache() {
    let forward = Forward::new(AttentionKernel::CubeStaged);
    forward.check(forward.at_every_setting(&PROMPTS_WIDE_FP8));
}

/// Every setting the routine lists over an `e4m3` cache whose first key draws every query's score
/// far above the others', as a model's attention sink does: the others' probabilities, cast to
/// `e4m3` beside the values, would round to zero while the softmax's sum still counts them.
#[test]
fn every_cube_staged_setting_keeps_the_weight_beside_an_fp8_sink() {
    let forward = Forward::new(AttentionKernel::CubeStaged);
    forward.check(forward.at_every_setting(&[PROMPT_SUNK_FP8]));
}

/// Every setting the routine lists over a cache quantized per tensor at a model's head dim: the
/// stages hold the keys and values as stored, the softmax reads the score under the keys' scale,
/// and the output drains under the values'.
#[test]
fn every_cube_staged_setting_reads_a_cache_quantized_per_tensor() {
    let forward = Forward::new(AttentionKernel::CubeStaged);
    forward.check(forward.at_every_setting(&PROMPTS_WIDE_PER_TENSOR));
}

/// `f16` values under a per-tensor scale beside `e4m3` keys keep their precision at every pipeline
/// depth: their stage holds them as stored, and the output drains under their scale.
#[test]
fn values_quantized_per_tensor_keep_their_precision_beside_fp8_keys() {
    let forward = Forward::new(AttentionKernel::CubeStaged);
    forward.check(forward.at(
        pipelined_lead_settings(),
        &[PROMPT_WIDE_FP8_KEYS_PER_TENSOR],
    ));
}

/// The lead setting across all three pipeline depths (`SINGLE`, `DOUBLE`, `TRIPLE`).
fn pipelined_lead_settings() -> [CubeStagedAttentionRoutineSettings; 3] {
    let lead = CubeStagedAttentionRoutineSettings::DEFAULT;
    [Pipelining::SINGLE, Pipelining::DOUBLE, Pipelining::TRIPLE].map(|pipelining| {
        CubeStagedAttentionRoutineSettings {
            microkernel: CubeStagedDualContractMicrokernelSettings {
                pipelining,
                ..lead.microkernel
            },
            ..lead
        }
    })
}

/// Full unmasked attention whose key length is an exact stage multiple runs only the pipelined
/// unmasked walk with a zero-stage tail across all pipeline depths.
#[test]
fn full_exact_staged_walk_matches_the_host() {
    let forward = Forward::new(AttentionKernel::CubeStaged);
    let case = AttentionCase {
        seq_q: 32,
        seq_kv: 64,
        visibility: AttentionVisibility::All,
        ..PROMPT
    };
    forward.check(forward.at(pipelined_lead_settings(), &[case]));
}

/// Full unmasked attention whose key length overhangs a stage boundary transitions from the
/// pipelined unmasked prefix to the single-stage bounds-checked tail across all pipeline depths.
#[test]
fn full_ragged_staged_walk_matches_the_host() {
    let forward = Forward::new(AttentionKernel::CubeStaged);
    let case = AttentionCase {
        seq_q: 21,
        seq_kv: 73,
        visibility: AttentionVisibility::All,
        ..PROMPT
    };
    forward.check(forward.at(pipelined_lead_settings(), &[case]));
}

/// Causal attention whose leading query box has zero unmasked steps runs the masked tail loop
/// directly across all pipeline depths.
#[test]
fn causal_short_prefix_staged_walk_matches_the_host() {
    let forward = Forward::new(AttentionKernel::CubeStaged);
    let case = AttentionCase {
        seq_q: 37,
        seq_kv: 37,
        ..PROMPT
    };
    forward.check(forward.at(pipelined_lead_settings(), &[case]));
}

/// Windowed attention runs leading and trailing boundary steps around its pipelined unmasked
/// interior across all pipeline depths, on both dense and paged long caches.
#[test]
fn windowed_staged_walk_matches_the_host() {
    let forward = Forward::new(AttentionKernel::CubeStaged);
    let case = AttentionCase {
        seq_q: 37,
        seq_kv: 97,
        visibility: AttentionVisibility::Window {
            anchor: QueryPlacement::Last,
            window_count: NonZeroUsize::new(29).unwrap(),
        },
        ..PROMPT
    };
    forward.check(forward.at(pipelined_lead_settings(), &[case, PROMPT_WINDOWED_LONG]));
    forward.check(forward.at_its_lead(&[
        DECODE_WINDOWED_LONG,
        PROMPT_WINDOWED_LONG_PAGED,
        PROMPT_WINDOWED_FIRST_LONG,
    ]));
}

/// Explicit per-cell masked attention runs a single pipelined masked walk with no unmasked prefix
/// across all pipeline depths.
#[test]
fn masked_staged_walk_matches_the_host() {
    let forward = Forward::new(AttentionKernel::CubeStaged);
    let case = AttentionCase {
        seq_q: 37,
        seq_kv: 97,
        ..PROMPT_MASKED
    };
    forward.check(forward.at(pipelined_lead_settings(), &[case]));
}

/// The cube staged routine's lead under a distance bias, causal, placed first and windowed: no
/// step takes the unbiased walk.
#[test]
fn the_cube_staged_routine_adds_a_distance_bias() {
    let forward = Forward::new(AttentionKernel::CubeStaged);
    forward.check(forward.at_its_lead(&PROMPTS_DISTANCE));
    forward.check(forward.at_its_lead(&PROMPTS_WINDOWED_LONG_DISTANCE));
    forward.check(forward.at_its_lead(&DECODES_WINDOWED_LONG_DISTANCE));
}

/// The cube staged routine's lead under a distance bias over a paged cache, `f16` and `e4m3`.
#[test]
fn the_cube_staged_routine_reads_a_distance_bias_over_a_paged_cache() {
    let forward = Forward::new(AttentionKernel::CubeStaged);
    forward.check(forward.at_its_lead(&PROMPTS_WIDE_PAGED_DISTANCE));
}

/// Planes splitting `val_dim` across 2 or 4 planes match the host at `head_dim = val_dim = 512`
/// (and `256`), including `logsumexp`, where only the first `DV` plane writes each row.
#[test]
fn the_cube_staged_routine_splits_value_dim_across_planes() {
    let forward = Forward::new(AttentionKernel::CubeStaged);
    let lead = CubeStagedAttentionRoutineSettings::DEFAULT;
    let settings = [(1, 2, 2, 2), (1, 1, 2, 2), (1, 2, 4, 2)].map(
        |(heads, planes_along_queries, planes_along_values, seq_kv)| {
            CubeStagedAttentionRoutineSettings {
                microkernel: CubeStagedDualContractMicrokernelSettings {
                    plane: PlaneFragmentDualContractMicrokernelSettings::fragments(1, seq_kv),
                    heads: NonZeroUsize::new(heads).unwrap(),
                    planes_along_queries: NonZeroUsize::new(planes_along_queries).unwrap(),
                    planes_along_values: NonZeroUsize::new(planes_along_values).unwrap(),
                    pipelining: Pipelining::DOUBLE,
                    layout: StageLayout::SwizzledBlocks,
                    ..lead.microkernel
                },
                ..lead
            }
        },
    );
    forward.check(forward.at(settings, &[PROMPT_HEAD_DIM_256, PROMPT_HEAD_DIM_512]));
}

/// The routine's lead under a lookahead, at the edges of its boxes.
#[test]
fn the_cube_staged_routine_sees_its_lookahead() {
    let forward = Forward::new(AttentionKernel::CubeStaged);
    forward.check(forward.at_its_lead(&LOOKAHEADS));
}

/// The same lookaheads, a row a query end to end.
#[test]
fn the_cube_staged_routine_sees_its_lookahead_over_queries_end_to_end() {
    let forward = Forward::new(AttentionKernel::CubeStaged);
    let end_to_end = LOOKAHEADS.map(|case| AttentionCase {
        end_to_end: true,
        ..case
    });
    forward.check(forward.at_its_lead(&end_to_end));
}

#[test]
fn the_cube_staged_routine_packs_unequal_runs_under_a_lookahead() {
    let forward = Forward::new(AttentionKernel::CubeStaged);
    forward.check(forward.at_its_lead(&[LOOKAHEAD_OVER_UNEQUAL_RUNS]));
}

#[test]
fn the_cube_staged_routine_takes_a_lookahead_beside_a_mask() {
    let forward = Forward::new(AttentionKernel::CubeStaged);
    forward.check(forward.at_its_lead(&[LOOKAHEAD_BESIDE_A_MASK]));
}

#[test]
fn the_cube_staged_routine_takes_a_lookahead_beside_a_distance_bias() {
    let forward = Forward::new(AttentionKernel::CubeStaged);
    forward.check(forward.at_its_lead(&[LOOKAHEAD_BESIDE_A_DISTANCE_BIAS]));
}

#[test]
fn the_cube_staged_routine_reads_one_lookahead_row_for_every_sequence() {
    let forward = Forward::new(AttentionKernel::CubeStaged);
    forward.check(forward.at_its_lead(&[LOOKAHEAD_IN_ONE_ROW]));
}

/// Fragment planes that split the keys, and the values too, under a lookahead.
#[test]
fn fragment_planes_splitting_keys_see_their_lookahead() {
    let forward = Forward::new(AttentionKernel::CubeStaged);
    let settings = [1, 2].map(|planes_along_values| {
        let lead = CubeStagedAttentionRoutineSettings::DEFAULT;
        CubeStagedAttentionRoutineSettings {
            microkernel: CubeStagedDualContractMicrokernelSettings {
                plane: PlaneFragmentDualContractMicrokernelSettings::fragments(1, 2)
                    .querying(LhsHolder::Registers)
                    .along(CacheLines::AsStored),
                heads: NonZeroUsize::MIN,
                planes_along_queries: NonZeroUsize::MIN,
                planes_along_keys: NonZeroUsize::new(2).unwrap(),
                planes_along_values: NonZeroUsize::new(planes_along_values).unwrap(),
                pipelining: Pipelining::SINGLE,
                layout: StageLayout::SwizzledBlocks,
            },
            ..lead
        }
    });
    forward.check(forward.at(settings, &LOOKAHEADS));
}

/// Fragment-score planes splitting keys (`planes_along_keys ∈ {2, 4}`) and values
/// (`planes_along_values ∈ {1, 2}`), including multi-row-group (`heads = 2`) boxes and short
/// causal/decode key runs where trailing `S`-planes are all-masked, match the host on both `out`
/// and `logsumexp`. Includes single-stage settings and an `e4m3` KV decode case so 64 KiB
/// shared-memory devices also execute every split-K/split-V/multi-group path.
#[test]
fn fragment_planes_splitting_keys_and_values_match_the_host() {
    let forward = Forward::new(AttentionKernel::CubeStaged);
    let lead = CubeStagedAttentionRoutineSettings::DEFAULT;
    let settings = [
        (1, 2, 1, 2, Pipelining::SINGLE),
        (1, 2, 2, 2, Pipelining::SINGLE),
        (1, 4, 2, 1, Pipelining::SINGLE),
        (2, 2, 2, 2, Pipelining::SINGLE),
        (1, 2, 1, 2, Pipelining::DOUBLE),
        (1, 2, 2, 4, Pipelining::DOUBLE),
        (1, 4, 2, 4, Pipelining::DOUBLE),
        (2, 2, 2, 4, Pipelining::DOUBLE),
    ]
    .map(
        |(heads, pk, pv, seq_kv, pipelining)| CubeStagedAttentionRoutineSettings {
            microkernel: CubeStagedDualContractMicrokernelSettings {
                plane: PlaneFragmentDualContractMicrokernelSettings::fragments(1, seq_kv)
                    .querying(LhsHolder::Registers)
                    .along(CacheLines::AsStored),
                heads: NonZeroUsize::new(heads).unwrap(),
                planes_along_queries: NonZeroUsize::MIN,
                planes_along_keys: NonZeroUsize::new(pk).unwrap(),
                planes_along_values: NonZeroUsize::new(pv).unwrap(),
                pipelining,
                layout: StageLayout::SwizzledBlocks,
            },
            ..lead
        },
    );
    let causal_short = AttentionCase {
        seq_q: 19,
        seq_kv: 19,
        ..PROMPT_WIDE
    };
    let decode_short = AttentionCase {
        seq_q: 1,
        seq_kv: 13,
        visibility: AttentionVisibility::All,
        ..PROMPT_WIDE
    };
    let [_, _, prompt_fp8] = PROMPTS_WIDE_FP8;
    let decode_fp8 = AttentionCase {
        seq_q: 1,
        seq_kv: 13,
        visibility: AttentionVisibility::All,
        ..prompt_fp8
    };
    forward.check(forward.at(
        settings,
        &[PROMPT_WIDE, causal_short, decode_short, decode_fp8],
    ));
}
