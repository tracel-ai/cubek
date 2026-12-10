//! The devices and problems the family's host-side tests run against.

use crate::kernels::{
    AttentionKey, AttentionKeyElements, AttentionRoutineProblem, AttentionVisibility,
    QueryPlacement, ScoreScale,
};
use cubecl::features::MmaConfig;
use cubecl::ir::{ElemType, FloatKind};
use cubek_std::Hardware;
use cubek_std::devices;

/// `hw` offering the square `edge`-wide instruction for `f16`, `bf16` and `f32` operands summed in
/// `f32`.
pub(crate) fn offering(hw: Hardware, edge: u32) -> Hardware {
    let square = |element| MmaConfig {
        a_type: element,
        b_type: element,
        cd_type: ElemType::Float(FloatKind::F32),
        m: edge,
        n: edge,
        k: edge,
    };
    devices::offering_cmma(
        hw,
        [
            square(ElemType::Float(FloatKind::F16)),
            square(ElemType::Float(FloatKind::BF16)),
            square(ElemType::Float(FloatKind::F32)),
        ],
    )
}

/// Qwen3-8B's attention at `f16`, 32 heads over 8 of 128: `queries` positions over `keys`, causal
/// past one position.
pub(crate) fn qwen(queries: usize, keys: usize) -> AttentionRoutineProblem {
    let f16 = ElemType::Float(FloatKind::F16);
    let visibility = AttentionVisibility::new(queries > 1, None, QueryPlacement::Last);
    let key = AttentionKey::new(
        AttentionKeyElements::one(f16),
        32,
        8,
        128,
        queries,
        keys,
        1,
        visibility,
        ScoreScale::standard(128),
        None,
        false,
        false,
    );
    AttentionRoutineProblem::try_from(&key).expect("an even group")
}

/// The logit with no value that query `query` of head `head` takes in: a few tenths either side
/// of the scores, which differ from row to row and head to head.
pub(crate) fn sink_ramp(query: usize, head: usize) -> f32 {
    ((3 * query + 5 * head) % 11) as f32 / 4. - 1.
}
