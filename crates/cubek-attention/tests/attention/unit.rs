//! The unit routine: each unit a box of one head's queries over every key it sees.

use cubek_attention::kernels::UnitAttentionRoutine;
use cubek_test_utils::ScopeChecker;

use crate::attention::{
    AttentionCase, DECODE, DECODE_WINDOWED, DECODES, Forward, PER_TENSOR, PROMPT, PROMPTS,
};
use core::num::NonZeroUsize;
use cubek_microkernel::attention::{AttentionVisibility, QueryPlacement};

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

/// The unit routine over sliding-window cases with non-zero walk start.
#[test]
fn the_unit_routine_matches_sliding_windows() {
    let forward = Forward::new(UnitAttentionRoutine);
    let windowed_last = AttentionCase {
        seq_q: 19,
        seq_kv: 137,
        visibility: AttentionVisibility::Windowed {
            window: NonZeroUsize::new(29).unwrap(),
            queries: QueryPlacement::Last,
        },
        ..PROMPT
    };
    let windowed_first = AttentionCase {
        visibility: AttentionVisibility::Windowed {
            window: NonZeroUsize::new(29).unwrap(),
            queries: QueryPlacement::First,
        },
        ..windowed_last
    };
    forward.check(forward.at_its_lead(&[DECODE_WINDOWED, windowed_last, windowed_first]));
}
