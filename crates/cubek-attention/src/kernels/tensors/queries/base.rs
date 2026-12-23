//! The queries of an attention, and where each sequence's sit among its keys.

use cubecl::tile::launch::Decline;
use cubek_std::tensor::PlainTensor;

/// What an attention routine declines where the sequences' queries lie end to end: one that merges
/// its split keys outside the tiles that place each sequence's run.
pub const PACKED_QUERIES_UNREAD: Decline = Decline::ShapeUnserved {
    why: "this attention routine reads queries as [b, h, q, d], every sequence the same q",
};

/// The queries of an attention's sequences, and each sequence's attended length `lengths`, `u32`
/// `[b]` on the device, or `[1]` for every sequence: sequence `b` attends its first `lengths[b]`
/// keys, and its `q_b` queries are the last `q_b` of them, at positions `lengths[b] - q_b ..
/// lengths[b]`, causal from there.
///
/// A decode step is either kind with one query a sequence.
#[derive(Debug, Clone)]
#[expect(
    clippy::large_enum_variant,
    reason = "one per launch, kept by value as the launch's other operands are; both arms are tensors"
)]
pub enum AttentionQueries {
    /// Every sequence's `q` queries, `[b, h, q, d]`.
    Dense {
        query: PlainTensor,
        lengths: PlainTensor,
    },
    /// The sequences' queries one after another, `[Σ q_b, h, d]`: sequence `b`'s are
    /// `ends[b - 1] .. ends[b]` along the first dim (from `0` for the first), of the `u32`
    /// cumulative counts `ends` `[b]`. `longest` is the most queries any sequence has, which the
    /// launch's grid covers.
    Packed {
        query: PlainTensor,
        ends: PlainTensor,
        longest: usize,
        lengths: PlainTensor,
    },
}
