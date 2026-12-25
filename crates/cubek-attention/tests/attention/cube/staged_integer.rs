//! The cube staged integer routine: a cube's units scoring rows rounded to 8-bit integers. Every case
//! is checked against a host that rounds the same rows the same way, but the ones on the error the
//! rounding leaves.

use core::num::NonZeroUsize;
use cubecl::ir::FloatKind;
use cubek_attention::{AllowedScoreRounding, AttentionKernel};
use cubek_microkernel::attention::{AttentionVisibility, QueryPlacement};
use cubek_test_utils::{HostDataVec, ScopeChecker, TestOutcome, ValidationResult};

use crate::attention::{
    AttentionCase, Forward, PER_TENSOR, PROMPT, PROMPT_HEAD_DIM_256, PROMPT_MASKED,
    PROMPT_SUNK_FP8, PROMPT_WIDE, PROMPTS, PROMPTS_DISTANCE, PROMPTS_WIDE_PAGED_DISTANCE,
    PROMPTS_WINDOWED_LONG_DISTANCE, RowKind,
};

/// A chunk of a prompt as a server runs it: a cache in pages no stage divides, sequences of their
/// own lengths, each side of the cache under a scale.
const PROMPT_SERVED: AttentionCase = AttentionCase {
    batch: 2,
    head_dim: 64,
    val_dim: 64,
    query: FloatKind::BF16,
    keys: FloatKind::E4M3,
    values: FloatKind::E4M3,
    scales: Some(PER_TENSOR),
    page_size: NonZeroUsize::new(24),
    lengths: Some(&[275, 193]),
    ..PROMPT_WIDE
};

fn forward() -> Forward {
    Forward::new(AttentionKernel::CubeStagedInteger)
}

/// `cases` whose rows may be rounded, one value of each far above the others.
fn rounded<const N: usize>(cases: [AttentionCase; N]) -> [AttentionCase; N] {
    cases.map(|case| AttentionCase {
        allowed_rounding: AllowedScoreRounding::EightBits,
        rows: RowKind::Uneven,
        ..case
    })
}

/// Every setting on every small prompt, masked or not: the cube's box overhangs their queries, their
/// heads and their keys.
#[test]
fn every_setting_rounds_as_the_host_on_a_box_past_the_problem() {
    let forward = forward();
    forward.check(forward.at_every_setting(&rounded(PROMPTS)));
}

/// Every setting over `bf16`, `f16` and `e4m3` caches, dense and in pages, at head dims of 64 and
/// 128, causal and not.
#[test]
fn every_setting_rounds_as_the_host_over_every_cache() {
    let forward = forward();
    let caches = [FloatKind::BF16, FloatKind::F16, FloatKind::E4M3];
    for (cache, page_size) in caches
        .into_iter()
        .flat_map(|cache| [None, NonZeroUsize::new(64)].map(|page_size| (cache, page_size)))
    {
        let query = match cache {
            FloatKind::F16 => FloatKind::F16,
            _ => FloatKind::BF16,
        };
        let causal = PROMPT_WIDE.visibility;
        let cases = [
            (64, causal),
            (128, causal),
            (64, AttentionVisibility::Attended),
        ]
        .map(|(dim, visibility)| AttentionCase {
            head_dim: dim,
            val_dim: dim,
            visibility,
            query,
            keys: cache,
            values: cache,
            page_size,
            ..PROMPT_WIDE
        });
        forward.check(forward.at_every_setting(&rounded(cases)));
    }
}

/// Every setting on a chunk of a prompt as a server runs it.
#[test]
fn every_setting_rounds_as_the_host_on_a_served_prompt() {
    let forward = forward();
    forward.check(forward.at_every_setting(&rounded([PROMPT_SERVED])));
}

/// Every setting where one side of the cache alone is stored in 8 bits.
#[test]
fn every_setting_reads_a_cache_half_in_8_bits() {
    let forward = forward();
    let cases = [
        AttentionCase {
            keys: FloatKind::E4M3,
            ..PROMPT_WIDE
        },
        AttentionCase {
            values: FloatKind::E4M3,
            ..PROMPT_WIDE
        },
    ];
    forward.check(forward.at_every_setting(&rounded(cases)));
}

/// Every setting beside a sink: the keys under it keep the weight the softmax's sum counts.
#[test]
fn every_setting_keeps_the_weight_beside_a_sink() {
    let forward = forward();
    let case = AttentionCase {
        allowed_rounding: AllowedScoreRounding::EightBits,
        ..PROMPT_SUNK_FP8
    };
    forward.check(forward.at_every_setting(&[case]));
}

/// Every setting where the queries, the keys and the heads of a group each end inside a box, the
/// group of three or of one head.
#[test]
fn every_setting_rounds_as_the_host_at_odd_groups() {
    let forward = forward();
    let cases = [(3, 1), (3, 3)].map(|(heads, kv_heads)| AttentionCase {
        heads,
        kv_heads,
        seq_q: 21,
        seq_kv: 73,
        ..PROMPT
    });
    forward.check(forward.at_every_setting(&rounded(cases)));
}

/// The lead at a head dim of 256, whose rows are of eight blocks, six heads to a group.
#[test]
fn the_lead_rounds_as_the_host_at_a_wide_head() {
    let forward = forward();
    forward.check(forward.at_its_lead(&rounded([PROMPT_HEAD_DIM_256])));
}

/// Every setting under a window whose edges fall inside a stage, and under a mask that differs from
/// head to head.
#[test]
fn a_window_and_a_mask_match_the_host() {
    let forward = forward();
    let windowed = AttentionVisibility::Windowed {
        queries: QueryPlacement::Last,
        window: NonZeroUsize::new(29).unwrap(),
    };
    let cases = [
        AttentionCase {
            visibility: windowed,
            ..PROMPT
        },
        PROMPT_MASKED,
    ]
    .map(|case| AttentionCase {
        seq_q: 37,
        seq_kv: 97,
        ..case
    });
    forward.check(forward.at_every_setting(&rounded(cases)));
}

/// The lead under a distance bias, causal, placed first, windowed and over a paged cache.
#[test]
fn the_lead_adds_a_distance_bias() {
    let forward = forward();
    forward.check(forward.at_its_lead(&rounded(PROMPTS_DISTANCE)));
    forward.check(forward.at_its_lead(&rounded(PROMPTS_WINDOWED_LONG_DISTANCE)));
    forward.check(forward.at_its_lead(&rounded(PROMPTS_WIDE_PAGED_DISTANCE)));
}

/// A query holding a NaN or an infinity writes NaN, and so does every query that sees such a key;
/// the others are what they are without them.
#[test]
fn a_row_that_is_not_finite_scores_no_number() {
    let forward = forward();
    let [case] = rounded([PROMPT]);
    let case = AttentionCase {
        rows: RowKind::NotFinite,
        ..case
    };
    forward.check(forward.at_every_setting(&[case]));
}

/// Over rows drawn evenly the rounding moves the output by under a hundredth of what the exact kernel
/// of the same shape writes, each as the root of its mean square, at head dims of 64 and 128.
#[test]
fn the_rounding_moves_the_output_by_under_a_hundredth() {
    let client = cubecl::test_device().client();
    let kernels = [
        (
            AttentionKernel::CubeStagedInteger,
            AllowedScoreRounding::EightBits,
        ),
        (
            AttentionKernel::CubeStagedRegisters,
            AllowedScoreRounding::None,
        ),
    ];
    for dim in [64, 128] {
        let outputs = kernels.map(|(kernel, allowed_rounding)| {
            let case = AttentionCase {
                head_dim: dim,
                val_dim: dim,
                allowed_rounding,
                ..PROMPT_WIDE
            };
            Forward::new(kernel).lead_output(&client, case)
        });
        let [Ok(rounded), Ok(exact)] = outputs else {
            let why = format!("the device lacks one of the kernels: {outputs:?}");
            TestOutcome::Validated(ValidationResult::Skipped(why)).enforce();
            return;
        };
        let square = |cells: &mut dyn Iterator<Item = f32>| cells.map(|x| x * x).sum::<f32>();
        let moved = square(&mut rounded.iter().zip(&exact).map(|(a, b)| a - b));
        let whole = square(&mut exact.iter().copied());
        assert!(
            moved > 0.0 && moved < 1e-4 * whole,
            "{dim}: {}",
            (moved / whole).sqrt()
        );
    }
}

/// Uneven rows tell the host's rounding from no rounding, in both shapes the other cases are of: the
/// outputs differ by more than the tolerance the kernel is held to.
#[test]
fn exact_scores_lie_past_the_tolerance_of_rounded_ones() {
    let forward = forward();
    for case in forward.at_its_lead(&rounded([PROMPT, PROMPT_WIDE])) {
        let exact = AttentionCase {
            allowed_rounding: AllowedScoreRounding::None,
            ..case.case
        };
        let [out, exact] = [case.case, exact].map(|case| {
            let [out, _] = case.reference();
            match out.data {
                HostDataVec::F32(out) => out,
                _ => unreachable!("the reference is in f32"),
            }
        });
        let farthest = out
            .iter()
            .zip(&exact)
            .map(|(rounded, exact)| (rounded - exact).abs())
            .fold(0.0, f32::max);
        let tolerance = forward.tolerance(&case);
        assert!(farthest > 2.0 * tolerance, "{farthest} within {tolerance}");
    }
}
