//! What every attention routine computes: `out = softmax(scale · q · kᵀ) · v` over the keys each
//! query sees, written `[b, q, h, dv]`, and each query's `ln Σ exp(score)` over them, `[b, h, q]`,
//! each into a caller's buffer whose axes lie in memory in another order. The cases are chosen to
//! be awkward: no step of queries or keys divides them, the queries sit among the keys last or
//! first, and a mask and a distance bias differ from head to head.

use core::f64::consts::LN_2;
use core::fmt::Debug;
use core::num::NonZeroUsize;
use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::Decline;
use cubecl::zspace::{Shape, Strides, shape};
use cubek_attention::{
    Attention, AttentionCache, AttentionCandidate, AttentionKernel, AttentionQueries,
    AttentionRoutineSettings, AttentionScoring, AttentionStrategy, AttentionTensors,
    AttentionWorkspace, CacheScales, KvSource, ScoreScale,
};
use cubek_std::Hardware;
use cubek_std::band::{BandAnchor as QueryPlacement, BandVisibility as AttentionVisibility};
use cubek_std::tensor::PlainTensor;
use cubek_test_utils::{
    Distribution, HostAttention, HostData, HostDataType, HostDataVec, HostQueries,
    HostQueryPlacement, ScopeChecker, TestInput, TestOutcome, ValidationResult, Written,
};
use half::{bf16, f16};
use std::collections::HashMap;

/// The shape of one attention, and how its queries see its keys.
#[derive(Debug, Clone, Copy)]
pub(crate) struct AttentionCase {
    pub batch: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub seq_q: usize,
    pub seq_kv: usize,
    pub head_dim: usize,
    pub val_dim: usize,
    pub visibility: AttentionVisibility,
    /// A mask's pattern, where the case has one: query `i` of head `h` in sequence `b` does not
    /// see key `j` where `hidden([b, h, i, j])` holds.
    pub hidden: Option<fn([usize; 4]) -> bool>,
    /// The element the query and output are stored in: `f16` by default, or `bf16` / `f32`.
    pub query: FloatKind,
    /// The element the cache stores its keys in: `f16` as the query, or `e4m3`, an FP8 cache's.
    pub keys: FloatKind,
    /// The element the cache stores its values in, as [`keys`](Self::keys) its keys.
    pub values: FloatKind,
    /// The one scale each side of the cache is stored under, where it has them: the attention
    /// reads the stored keys and values times their side's scale.
    pub scales: Option<KvScales>,
    /// The positions a page holds where the cache lies in pools of pages, its sequences' pages in
    /// another order than their positions. `None` where each sequence lies whole.
    pub page_size: Option<NonZeroUsize>,
    /// `Some(e)` draws the first key as a model's attention sink: every query's score at it lies
    /// about `e · ln 2` above its others', whose probabilities fall about `2^-e` under its own and,
    /// where the keys are many, still hold a large share of the row's weight together. The sink's
    /// value is near zero, as a model's sink's is, and the others' lie in `[0, 2)`, so the output
    /// is what that share carries. `None` where the scores lie close.
    pub sink_exponent: Option<u32>,
    /// A distance bias, where the case has one.
    pub distance_bias: Option<DistanceTable>,
    /// The keys each sequence attends, fewer than `seq_kv` where the cache is longer than its
    /// sequences. `None` where every sequence attends all `seq_kv`.
    pub lengths: Option<&'static [usize]>,
    /// The keys past its own position query `i` of sequence `b` also sees, `lookahead([b, i])`,
    /// where the case has a lookahead.
    pub lookahead: Option<fn([usize; 2]) -> usize>,
    /// Whether every sequence's queries lie end to end.
    pub end_to_end: bool,
    /// How many of the `seq_q` queries each sequence has where they lie end to end; `None` where
    /// each has all of them.
    pub runs: Option<&'static [usize]>,
    /// Whether the lookahead is one row, `[1, q]`, every sequence reads.
    pub lookahead_row_shared: bool,
}

/// A distance bias's table: query `i` of head `h` in sequence `b` adds `cell([b, h, i, d])` to its
/// score over the key `d` positions before it, for `d` below `extent`, and nothing past it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct DistanceTable {
    pub extent: usize,
    pub cell: fn([usize; 4]) -> f32,
}

/// A table of nine distances, fewer than most queries reach back, that differs from head to head
/// and from query to query, so a routine reading another head's or query's row is caught.
const NINE_DISTANCES: DistanceTable = DistanceTable {
    extent: 9,
    cell: AttentionCase::ramp,
};

/// A table of 53 distances, more than any prompt or decode case's keys reach back: a routine takes
/// a table longer than its keys and reads it right.
const DISTANCES_PAST_THE_KEYS: DistanceTable = DistanceTable {
    extent: 53,
    ..NINE_DISTANCES
};

/// The scale over every key, and the one over every value, a cache quantized per tensor is
/// stored under.
#[derive(Debug, Clone, Copy)]
pub(crate) struct KvScales {
    pub key: f32,
    pub value: f32,
}

/// Scales of a cache quantized per tensor: neither is 1, and the keys' is not the values'.
pub(crate) const PER_TENSOR: KvScales = KvScales {
    key: 0.37,
    value: 2.5,
};

/// A prompt chunk of two groups of two query heads: no step of queries or keys divides it evenly.
pub(crate) const PROMPT: AttentionCase = AttentionCase {
    batch: 1,
    heads: 4,
    kv_heads: 2,
    seq_q: 13,
    seq_kv: 37,
    head_dim: 32,
    val_dim: 32,
    visibility: AttentionVisibility::Causal {
        anchor: QueryPlacement::Last,
    },
    hidden: None,
    query: FloatKind::F16,
    keys: FloatKind::F16,
    values: FloatKind::F16,
    scales: None,
    page_size: None,
    sink_exponent: None,
    distance_bias: None,
    lengths: None,
    lookahead: None,
    end_to_end: false,
    runs: None,
    lookahead_row_shared: false,
};

/// A causal prompt chunk at a head dim of 128, the one a model's prefill runs: four query heads to
/// a key head, and queries and keys no box of either divides.
pub(crate) const PROMPT_WIDE: AttentionCase = AttentionCase {
    heads: 8,
    kv_heads: 2,
    seq_q: 70,
    seq_kv: 300,
    head_dim: 128,
    val_dim: 128,
    ..PROMPT
};

/// The wide prompt at a head dim of 256, six query heads to a key head: Qwen3.8 27B's heads on
/// one card of four under tensor parallelism, whose output a plane holds sixteen fragments wide.
pub(crate) const PROMPT_HEAD_DIM_256: AttentionCase = AttentionCase {
    heads: 6,
    kv_heads: 1,
    head_dim: 256,
    val_dim: 256,
    ..PROMPT_WIDE
};

/// A causal prompt chunk at head dim 512 with non-power-of-two sequence extents, exercising
/// `planes_along_values` splitting.
pub(crate) const PROMPT_HEAD_DIM_512: AttentionCase = AttentionCase {
    heads: 8,
    kv_heads: 1,
    seq_q: 35,
    seq_kv: 130,
    head_dim: 512,
    val_dim: 512,
    ..PROMPT
};

/// A small-query verification step at head dim 256 over six query heads sharing one key head.
pub const VERIFY_HEAD_DIM_256: AttentionCase = AttentionCase {
    seq_q: 7,
    ..PROMPT_HEAD_DIM_256
};

/// [`VERIFY_HEAD_DIM_256`] over an `e4m3` cache.
pub const VERIFY_HEAD_DIM_256_FP8: AttentionCase = AttentionCase {
    keys: FloatKind::E4M3,
    values: FloatKind::E4M3,
    ..VERIFY_HEAD_DIM_256
};

/// A decode step at a model's head dim: one position of the wide prompt's heads.
pub(crate) const DECODE_WIDE: AttentionCase = AttentionCase {
    seq_q: 1,
    visibility: AttentionVisibility::All,
    ..PROMPT_WIDE
};

/// `case` over each FP8 cache: `e4m3` keys, `e4m3` values, and both, beside the `f16` query.
pub(crate) const fn fp8_caches(case: AttentionCase) -> [AttentionCase; 3] {
    [
        AttentionCase {
            keys: FloatKind::E4M3,
            ..case
        },
        AttentionCase {
            values: FloatKind::E4M3,
            ..case
        },
        AttentionCase {
            keys: FloatKind::E4M3,
            values: FloatKind::E4M3,
            ..case
        },
    ]
}

/// The wide prompt over every FP8 cache.
pub(crate) const PROMPTS_WIDE_FP8: [AttentionCase; 3] = fp8_caches(PROMPT_WIDE);

/// The wide prompt over two thousand positions of an `e4m3` cache under a sink `2^11` above the
/// other keys: many of their probabilities fall under `e4m3`'s least value, `2^-9`.
pub(crate) const PROMPT_SUNK_FP8: AttentionCase = AttentionCase {
    seq_kv: 2000,
    keys: FloatKind::E4M3,
    values: FloatKind::E4M3,
    sink_exponent: Some(11),
    ..PROMPT_WIDE
};

/// The wide decode step over every FP8 cache.
pub(crate) const DECODES_WIDE_FP8: [AttentionCase; 3] = fp8_caches(DECODE_WIDE);

/// The wide decode step with a `bf16` query over an `e4m3` cache.
pub(crate) const DECODE_WIDE_BF16_FP8: AttentionCase = AttentionCase {
    query: FloatKind::BF16,
    keys: FloatKind::E4M3,
    values: FloatKind::E4M3,
    ..DECODE_WIDE
};

/// The wide decode step over mixed `e4m3`/`f16` caches quantized per tensor ([`PER_TENSOR`]).
pub(crate) const DECODES_WIDE_MIXED_FP8_PER_TENSOR: [AttentionCase; 2] = [
    AttentionCase {
        keys: FloatKind::E4M3,
        values: FloatKind::F16,
        scales: Some(PER_TENSOR),
        ..DECODE_WIDE
    },
    AttentionCase {
        keys: FloatKind::F16,
        values: FloatKind::E4M3,
        scales: Some(PER_TENSOR),
        ..DECODE_WIDE
    },
];

/// `case` over a cache quantized per tensor ([`PER_TENSOR`]): `e4m3` keys and values, and `f16`
/// ones, each side under its own scale.
pub(crate) const fn per_tensor_caches(case: AttentionCase) -> [AttentionCase; 2] {
    let scales = Some(PER_TENSOR);
    [
        AttentionCase {
            keys: FloatKind::E4M3,
            values: FloatKind::E4M3,
            scales,
            ..case
        },
        AttentionCase { scales, ..case },
    ]
}

/// The wide prompt over a cache quantized per tensor.
pub(crate) const PROMPTS_WIDE_PER_TENSOR: [AttentionCase; 2] = per_tensor_caches(PROMPT_WIDE);

/// The wide prompt over `e4m3` keys beside `f16` values, each side quantized per tensor, the
/// values under a scale large enough that rounding them to the keys' element would miss the host.
pub(crate) const PROMPT_WIDE_FP8_KEYS_PER_TENSOR: AttentionCase = AttentionCase {
    keys: FloatKind::E4M3,
    scales: Some(KvScales {
        value: 10.0,
        ..PER_TENSOR
    }),
    ..PROMPT_WIDE
};

/// The wide decode step over a cache quantized per tensor.
pub(crate) const DECODES_WIDE_PER_TENSOR: [AttentionCase; 2] = per_tensor_caches(DECODE_WIDE);

/// `case` over a cache in pages of 64 positions, `f16` and `e4m3`, as serving stores it.
pub(crate) const fn paged_caches(case: AttentionCase) -> [AttentionCase; 2] {
    let page_size = NonZeroUsize::new(64);
    let [_, _, fp8] = fp8_caches(case);
    [
        AttentionCase { page_size, ..case },
        AttentionCase { page_size, ..fp8 },
    ]
}

/// The wide prompt over a paged cache.
pub(crate) const PROMPTS_WIDE_PAGED: [AttentionCase; 2] = paged_caches(PROMPT_WIDE);

/// The wide prompt over every paged FP8 cache combination (`e4m3` keys, `e4m3` values, and both)
/// in `f16`, plus `bf16` query over `e4m3` KV at `head_dim = 64` (multi-batch, per-tensor scaled,
/// non-multiple sequence and page sizes).
pub(crate) const PROMPTS_WIDE_PAGED_FP8: [AttentionCase; 5] = {
    let page_size = NonZeroUsize::new(64);
    let [k_fp8, v_fp8, both_fp8] = PROMPTS_WIDE_FP8;
    [
        AttentionCase { page_size, ..k_fp8 },
        AttentionCase { page_size, ..v_fp8 },
        AttentionCase {
            page_size,
            ..both_fp8
        },
        AttentionCase {
            batch: 2,
            heads: 8,
            kv_heads: 2,
            seq_q: 70,
            seq_kv: 300,
            head_dim: 64,
            val_dim: 64,
            query: FloatKind::BF16,
            keys: FloatKind::E4M3,
            values: FloatKind::E4M3,
            scales: Some(PER_TENSOR),
            page_size,
            lengths: Some(&[275, 193]),
            ..PROMPT
        },
        AttentionCase {
            page_size: NonZeroUsize::new(24),
            query: FloatKind::BF16,
            ..both_fp8
        },
    ]
};

/// The wide decode step over a paged cache (`f16` and `e4m3`), plus `bf16` query over paged `e4m3`
/// at `head_dim = 64` with multi-batch lengths.
pub(crate) const DECODES_WIDE_PAGED: [AttentionCase; 3] = {
    let [f16_paged, fp8_paged] = paged_caches(DECODE_WIDE);
    [
        f16_paged,
        fp8_paged,
        AttentionCase {
            batch: 2,
            heads: 8,
            kv_heads: 2,
            seq_q: 1,
            seq_kv: 300,
            head_dim: 64,
            val_dim: 64,
            query: FloatKind::BF16,
            keys: FloatKind::E4M3,
            values: FloatKind::E4M3,
            scales: Some(PER_TENSOR),
            page_size: NonZeroUsize::new(64),
            lengths: Some(&[275, 193]),
            ..DECODE_WIDE
        },
    ]
};

/// A causal prompt over a paged `f32` cache (exercising `f32 -> tf32` on NVIDIA and exact `f32`
/// where offered).
pub(crate) const PROMPT_PAGED_F32: AttentionCase = AttentionCase {
    seq_q: 37,
    seq_kv: 130,
    query: FloatKind::F32,
    keys: FloatKind::F32,
    values: FloatKind::F32,
    page_size: NonZeroUsize::new(24),
    ..PROMPT_WIDE
};

/// The prompt of head dim 256 over a paged cache.
pub(crate) const PROMPTS_HEAD_DIM_256_PAGED: [AttentionCase; 2] = paged_caches(PROMPT_HEAD_DIM_256);

/// A single position of the same heads, which a routine walks the group of as its queries.
pub(crate) const DECODE: AttentionCase = AttentionCase {
    seq_q: 1,
    visibility: AttentionVisibility::All,
    ..PROMPT
};

/// A single position seeing only the last five of its keys: most of the boxes a routine splits the
/// keys into see none of them, and merge nothing.
pub(crate) const DECODE_WINDOWED: AttentionCase = AttentionCase {
    visibility: AttentionVisibility::Trailing {
        window_count: match NonZeroUsize::new(5) {
            Some(window) => window,
            None => unreachable!(),
        },
    },
    ..DECODE
};

/// A single position over 517 keys seeing the last 137: non-zero start step, interior unmasked
/// steps and boundary steps on both ends.
pub(crate) const DECODE_WINDOWED_LONG: AttentionCase = AttentionCase {
    seq_kv: 517,
    visibility: AttentionVisibility::Trailing {
        window_count: match NonZeroUsize::new(137) {
            Some(window) => window,
            None => unreachable!(),
        },
    },
    ..DECODE_WIDE
};

/// [`DECODE_WINDOWED_LONG`] over a paged cache of 64-key pages: exercises interior unmasked pages
/// and leading/trailing in-page step clipping.
pub(crate) const DECODE_WINDOWED_LONG_PAGED: AttentionCase = AttentionCase {
    page_size: NonZeroUsize::new(64),
    ..DECODE_WINDOWED_LONG
};

/// A single position over 517 keys seeing only the last 5: only one interleaved cube is active,
/// sitting at a non-zero cube turn that remaps to slot `0`.
pub(crate) const DECODE_WINDOWED_TINY_LONG: AttentionCase = AttentionCase {
    seq_kv: 517,
    visibility: AttentionVisibility::Trailing {
        window_count: match NonZeroUsize::new(5) {
            Some(window) => window,
            None => unreachable!(),
        },
    },
    ..DECODE_WIDE
};

/// A causal windowed prompt over 517 keys with window 137 placed last: every box starts past key 0
/// with leading masked, interior unmasked, and trailing masked steps.
pub(crate) const PROMPT_WINDOWED_LONG: AttentionCase = AttentionCase {
    seq_kv: 517,
    visibility: AttentionVisibility::Window {
        window_count: match NonZeroUsize::new(137) {
            Some(window) => window,
            None => unreachable!(),
        },
        anchor: QueryPlacement::Last,
    },
    ..PROMPT_WIDE
};

/// [`PROMPT_WINDOWED_LONG`] over a paged cache of 64-key pages.
pub(crate) const PROMPT_WINDOWED_LONG_PAGED: AttentionCase = AttentionCase {
    page_size: NonZeroUsize::new(64),
    ..PROMPT_WINDOWED_LONG
};

/// A causal windowed prompt over 517 keys with window 29 placed first: later query boxes start
/// past key 0 while early boxes start at 0.
pub(crate) const PROMPT_WINDOWED_FIRST_LONG: AttentionCase = AttentionCase {
    seq_kv: 517,
    visibility: AttentionVisibility::Window {
        window_count: match NonZeroUsize::new(29) {
            Some(window) => window,
            None => unreachable!(),
        },
        anchor: QueryPlacement::First,
    },
    ..PROMPT_WIDE
};

/// The prompt with its queries placed first among the keys: query `i` sees the keys up to `i`.
pub(crate) const PROMPT_PLACED_FIRST: AttentionCase = AttentionCase {
    visibility: AttentionVisibility::Causal {
        anchor: QueryPlacement::First,
    },
    ..PROMPT
};

/// The prompt under a mask, on top of its causal diagonal.
pub(crate) const PROMPT_MASKED: AttentionCase = AttentionCase {
    hidden: Some(AttentionCase::stripes),
    ..PROMPT
};

/// The prompt under a mask, its queries placed first.
pub(crate) const PROMPT_MASKED_PLACED_FIRST: AttentionCase = AttentionCase {
    hidden: Some(AttentionCase::stripes),
    ..PROMPT_PLACED_FIRST
};

/// A single position under a mask, its group's heads walked as its queries.
pub(crate) const DECODE_MASKED: AttentionCase = AttentionCase {
    hidden: Some(AttentionCase::stripes),
    ..DECODE
};

/// The prompt under a distance bias: most keys lie past the table's extent and take no bias.
const PROMPT_DISTANCE: AttentionCase = AttentionCase {
    distance_bias: Some(NINE_DISTANCES),
    ..PROMPT
};

/// The prompt under a distance bias, its queries placed first.
const PROMPT_PLACED_FIRST_DISTANCE: AttentionCase = AttentionCase {
    distance_bias: Some(NINE_DISTANCES),
    ..PROMPT_PLACED_FIRST
};

/// Two prompt sequences attending fewer keys than the cache holds, each its own number, under a
/// distance bias: the bias is counted from each sequence's own end.
const PROMPT_LENGTHS_DISTANCE: AttentionCase = AttentionCase {
    batch: 2,
    seq_kv: 48,
    lengths: Some(&[37, 29]),
    ..PROMPT_DISTANCE
};

/// The prompt seeing the six keys up to each query, under a distance bias of four of them: the
/// window and the table end at different keys.
const PROMPT_WINDOWED_DISTANCE: AttentionCase = AttentionCase {
    visibility: AttentionVisibility::Window {
        window_count: match NonZeroUsize::new(6) {
            Some(window) => window,
            None => unreachable!(),
        },
        anchor: QueryPlacement::Last,
    },
    distance_bias: Some(DistanceTable {
        extent: 4,
        ..NINE_DISTANCES
    }),
    ..PROMPT
};

/// The prompt under a distance table longer than its keys.
const PROMPT_LONG_TABLE_DISTANCE: AttentionCase = AttentionCase {
    distance_bias: Some(DISTANCES_PAST_THE_KEYS),
    ..PROMPT
};

/// The prompt under a distance bias and a mask hiding every key from one row: the row sees no
/// key, biased or not, and writes zeros.
const PROMPT_BLIND_ROW_DISTANCE: AttentionCase = AttentionCase {
    hidden: Some(AttentionCase::blind_row),
    ..PROMPT_DISTANCE
};

/// A single position under a distance bias, its group's heads walked as its queries.
const DECODE_DISTANCE: AttentionCase = AttentionCase {
    distance_bias: Some(NINE_DISTANCES),
    ..DECODE
};

/// A single position under a distance table longer than its keys.
const DECODE_LONG_TABLE_DISTANCE: AttentionCase = AttentionCase {
    distance_bias: Some(DISTANCES_PAST_THE_KEYS),
    ..DECODE
};

/// A single position seeing its last five keys, under a distance bias of three of them.
const DECODE_WINDOWED_DISTANCE: AttentionCase = AttentionCase {
    distance_bias: Some(DistanceTable {
        extent: 3,
        ..NINE_DISTANCES
    }),
    ..DECODE_WINDOWED
};

/// Two single positions attending fewer keys than the cache holds, each its own number, under a
/// distance bias.
const DECODE_LENGTHS_DISTANCE: AttentionCase = AttentionCase {
    batch: 2,
    seq_kv: 48,
    lengths: Some(&[37, 29]),
    ..DECODE_DISTANCE
};

/// A single position under a distance bias and a mask hiding every key from one head.
const DECODE_BLIND_ROW_DISTANCE: AttentionCase = AttentionCase {
    hidden: Some(AttentionCase::blind_row),
    ..DECODE_DISTANCE
};

/// Every prompt case under a distance bias: placed last and first, windowed, over sequences of
/// their own lengths, with a row that sees no key, and under a table longer than the keys.
pub(crate) const PROMPTS_DISTANCE: [AttentionCase; 6] = [
    PROMPT_DISTANCE,
    PROMPT_LONG_TABLE_DISTANCE,
    PROMPT_PLACED_FIRST_DISTANCE,
    PROMPT_WINDOWED_DISTANCE,
    PROMPT_LENGTHS_DISTANCE,
    PROMPT_BLIND_ROW_DISTANCE,
];

/// Every decode case under a distance bias: whole, windowed, over sequences of their own lengths,
/// with a head that sees no key, and under a table longer than the keys.
pub(crate) const DECODES_DISTANCE: [AttentionCase; 5] = [
    DECODE_DISTANCE,
    DECODE_LONG_TABLE_DISTANCE,
    DECODE_WINDOWED_DISTANCE,
    DECODE_LENGTHS_DISTANCE,
    DECODE_BLIND_ROW_DISTANCE,
];

/// The wide prompt under a distance bias of a hundred of its three hundred keys, over a paged
/// cache: the table is read by distance, wherever the pages lie.
pub(crate) const PROMPTS_WIDE_PAGED_DISTANCE: [AttentionCase; 2] = paged_caches(AttentionCase {
    distance_bias: Some(DistanceTable {
        extent: 100,
        ..NINE_DISTANCES
    }),
    ..PROMPT_WIDE
});

/// The wide decode step under a distance bias of a hundred keys, over a paged cache.
pub(crate) const DECODES_WIDE_PAGED_DISTANCE: [AttentionCase; 2] = paged_caches(AttentionCase {
    distance_bias: Some(DistanceTable {
        extent: 100,
        ..NINE_DISTANCES
    }),
    ..DECODE_WIDE
});

/// A table of a hundred distances, which ends inside [`PROMPT_WINDOWED_LONG`]'s window.
const HUNDRED_DISTANCES: DistanceTable = DistanceTable {
    extent: 100,
    ..NINE_DISTANCES
};

/// The long windowed prompts under a distance bias, over sequences and pages: a walk that starts
/// past key 0 still counts each distance from the query.
pub(crate) const PROMPTS_WINDOWED_LONG_DISTANCE: [AttentionCase; 3] = [
    AttentionCase {
        distance_bias: Some(HUNDRED_DISTANCES),
        ..PROMPT_WINDOWED_LONG
    },
    AttentionCase {
        distance_bias: Some(HUNDRED_DISTANCES),
        ..PROMPT_WINDOWED_LONG_PAGED
    },
    AttentionCase {
        distance_bias: Some(NINE_DISTANCES),
        ..PROMPT_WINDOWED_FIRST_LONG
    },
];

/// The long windowed decode steps under a distance bias, over sequences and pages.
pub(crate) const DECODES_WINDOWED_LONG_DISTANCE: [AttentionCase; 2] = [
    AttentionCase {
        distance_bias: Some(HUNDRED_DISTANCES),
        ..DECODE_WINDOWED_LONG
    },
    AttentionCase {
        distance_bias: Some(HUNDRED_DISTANCES),
        ..DECODE_WINDOWED_LONG_PAGED
    },
];

/// A small-query step of four query heads a key head under a distance bias: heads that share keys
/// each read their own row of the table. Its head dim leaves a multi-head box in 64 KiB.
pub(crate) const VERIFY_DISTANCE: AttentionCase = AttentionCase {
    seq_q: 7,
    distance_bias: Some(HUNDRED_DISTANCES),
    ..PROMPT_WIDE
};

/// Three sequences of unequal length under a window, the queries first among the keys: the first
/// query of a box looks farther than every other.
const LOOKAHEAD_FIRST_ROW: AttentionCase = AttentionCase {
    batch: 3,
    seq_kv: 137,
    visibility: AttentionVisibility::Window {
        window_count: match NonZeroUsize::new(29) {
            Some(window) => window,
            None => unreachable!(),
        },
        anchor: QueryPlacement::First,
    },
    lengths: Some(&[137, 90, 61]),
    lookahead: Some(AttentionCase::widest_first),
    ..PROMPT
};

/// Lookaheads at the edges of a box: on its first query, on the last query, which the padded rows
/// past it read, over a cache the queries are the last positions of, over a paged cache, and on
/// the first queries of boxes past the first.
pub(crate) const LOOKAHEADS: [AttentionCase; 5] = [
    LOOKAHEAD_FIRST_ROW,
    AttentionCase {
        lookahead: Some(AttentionCase::widest_last),
        ..LOOKAHEAD_FIRST_ROW
    },
    AttentionCase {
        visibility: AttentionVisibility::Window {
            window_count: match NonZeroUsize::new(29) {
                Some(window) => window,
                None => unreachable!(),
            },
            anchor: QueryPlacement::Last,
        },
        lookahead: Some(AttentionCase::widest_first),
        ..LOOKAHEAD_FIRST_ROW
    },
    AttentionCase {
        page_size: NonZeroUsize::new(16),
        ..LOOKAHEAD_FIRST_ROW
    },
    AttentionCase {
        seq_q: 37,
        lookahead: Some(AttentionCase::widest_on_later_boxes),
        ..LOOKAHEAD_FIRST_ROW
    },
];

/// Queries end to end in runs so unequal that the launch packs their rows into fewer boxes than
/// the longest run gives every sequence.
pub(crate) const LOOKAHEAD_OVER_UNEQUAL_RUNS: AttentionCase = AttentionCase {
    seq_q: 40,
    end_to_end: true,
    runs: Some(&[40, 3, 1]),
    ..LOOKAHEAD_FIRST_ROW
};

pub(crate) const LOOKAHEAD_BESIDE_A_MASK: AttentionCase = AttentionCase {
    hidden: Some(AttentionCase::stripes),
    ..LOOKAHEAD_FIRST_ROW
};

/// A key a lookahead admits past its query is weighed as distance zero.
pub(crate) const LOOKAHEAD_BESIDE_A_DISTANCE_BIAS: AttentionCase = AttentionCase {
    distance_bias: Some(NINE_DISTANCES),
    ..LOOKAHEAD_FIRST_ROW
};

pub(crate) const LOOKAHEAD_IN_ONE_ROW: AttentionCase = AttentionCase {
    lookahead_row_shared: true,
    ..LOOKAHEAD_FIRST_ROW
};

/// A first query looking hundreds of keys past a narrow window.
pub(crate) const LOOKAHEAD_PAST_THE_WINDOW: AttentionCase = AttentionCase {
    seq_kv: 1031,
    visibility: AttentionVisibility::Window {
        window_count: match NonZeroUsize::new(9) {
            Some(window) => window,
            None => unreachable!(),
        },
        anchor: QueryPlacement::First,
    },
    lengths: Some(&[1031, 700, 300]),
    lookahead: Some(AttentionCase::far_first),
    ..LOOKAHEAD_FIRST_ROW
};

/// The prompt under a lookahead no query looks past itself with.
pub(crate) const PROMPT_LOOKING_NOWHERE: AttentionCase = AttentionCase {
    lookahead: Some(AttentionCase::nowhere),
    ..PROMPT
};

/// Every prompt case a routine of many positions is checked on.
pub(crate) const PROMPTS: [AttentionCase; 4] = [
    PROMPT,
    PROMPT_PLACED_FIRST,
    PROMPT_MASKED,
    PROMPT_MASKED_PLACED_FIRST,
];

/// Every decode case a routine of single positions is checked on.
pub(crate) const DECODES: [AttentionCase; 2] = [DECODE, DECODE_MASKED];

impl AttentionCase {
    pub(crate) fn scale(&self) -> f64 {
        1. / (self.head_dim as f64).sqrt()
    }

    /// A mask that differs from head to head, so a routine reading another head's cells is caught.
    /// It never hides the first key, which a query placed first may be the only one to see.
    fn stripes([_batch, head, query, key]: [usize; 4]) -> bool {
        key > 0 && (query + 2 * key + 3 * head).is_multiple_of(5)
    }

    /// A distance bias's cell, in `[-1.5, 1.5]`, that differs from head to head and query to query.
    fn ramp([batch, head, query, distance]: [usize; 4]) -> f32 {
        ((batch + 3 * head + 5 * query + 7 * distance) % 13) as f32 / 4. - 1.5
    }

    /// A mask hiding every key from query 0 of head 1.
    fn blind_row([_batch, head, query, _key]: [usize; 4]) -> bool {
        head == 1 && query == 0
    }

    fn widest_first([batch, query]: [usize; 2]) -> usize {
        match query {
            0 => 60 + batch,
            8 => 40,
            _ => query % 3,
        }
    }

    fn widest_last([batch, query]: [usize; 2]) -> usize {
        match query {
            12 => 50 + batch,
            _ => query % 3,
        }
    }

    fn widest_on_later_boxes([batch, query]: [usize; 2]) -> usize {
        match query {
            16 => 50 + batch,
            36 => 40,
            _ => query % 3,
        }
    }

    fn far_first([_batch, query]: [usize; 2]) -> usize {
        match query {
            0 => 900,
            _ => 0,
        }
    }

    fn nowhere(_: [usize; 2]) -> usize {
        0
    }

    /// The keys sequence `b` attends.
    fn attended(&self, b: usize) -> usize {
        self.lengths.map_or(self.seq_kv, |lengths| lengths[b])
    }

    /// The queries sequence `b` has.
    fn run(&self, b: usize) -> usize {
        self.runs.map_or(self.seq_q, |runs| runs[b])
    }

    /// The queries of the sequences before `b`, where its own start end to end.
    fn queries_before(&self, b: usize) -> usize {
        (0..b).map(|b| self.run(b)).sum()
    }

    /// The keys past its position query `i` of sequence `b` sees by the lookahead.
    fn ahead(&self, b: usize, i: usize) -> usize {
        let row = match self.lookahead_row_shared {
            true => 0,
            false => b,
        };
        self.lookahead.map_or(0, |count| count([row, i]))
    }

    /// Sequence `b`'s queries among the keys it attends.
    fn queries(&self, b: usize) -> HostQueries {
        let placement = match self.visibility.anchor() {
            Some(QueryPlacement::First) => HostQueryPlacement::First,
            Some(QueryPlacement::Last) => HostQueryPlacement::Last,
            None => HostQueryPlacement::Unplaced,
        };
        HostQueries {
            query_count: self.run(b),
            key_count: self.attended(b),
            placement,
        }
    }

    /// What the score of query `i` of head `h` in sequence `b` over key `j` is summed with, where
    /// the query sees the key: its distance bias's cell at their distance, zero past the table or
    /// where the case has no bias.
    fn score_bias(&self, b: usize, h: usize, i: usize, j: usize) -> f64 {
        let biased = |table: DistanceTable| {
            let queries = self.queries(b);
            // A key past the query, as a lookahead admits, is weighed as distance zero.
            let position = (i + queries.end_position()).saturating_sub(self.run(b));
            let distance = queries.biased_distance(i, j.min(position), table.extent)?;
            Some((table.cell)([b, h, i, distance]) as f64)
        };
        self.distance_bias.and_then(biased).unwrap_or(0.0)
    }

    /// Whether query `i` of head `h` in sequence `b` sees key `j`: the queries sit among the keys
    /// as the visibility places them, the last positions or the first, and the mask hides what it
    /// hides.
    pub(crate) fn sees(&self, b: usize, h: usize, i: usize, j: usize) -> bool {
        let (queries, keys) = (self.run(b), self.attended(b));
        let queries_end = self.queries(b).end_position();
        let mut seen = j < keys;
        if self.visibility.is_causal() {
            seen &= j + queries <= i + queries_end + self.ahead(b, i);
        }
        if let Some(window) = self.visibility.window_count() {
            seen &= match self.visibility.is_causal() {
                true => j + queries + window.get() > i + queries_end,
                false => j + window.get() >= keys,
            };
        }
        if let Some(hidden) = self.hidden {
            seen &= !hidden([b, h, i, j]);
        }
        seen
    }

    /// The query `[b, h, q, d]`, key `[b, kv, s, d]` and value `[b, kv, s, dv]`, each drawn
    /// uniformly from `[-1, 1)` by a generator seeded with its own salt, then rounded to the
    /// element it is stored in: no two positions, heads, pages or batches of an input hold the
    /// same numbers, so a routine that reads the wrong one is caught. Under a sink, every query's
    /// first dim is 1 and the first key's is `e · ln 2` over the score's scale, as the key's
    /// element rounds it, and the first key's value is its draw over 64 while every other value is
    /// its draw plus 1 ([`sink_exponent`](Self::sink_exponent)).
    fn inputs(&self) -> [(Vec<f32>, [usize; 4]); 3] {
        let sink = self
            .sink_exponent
            .map(|exponent| (f64::from(exponent) * LN_2 / self.scale()) as f32);
        let input = |shape: [usize; 4],
                     salt: u64,
                     element: FloatKind,
                     sunk: &dyn Fn(usize, usize, f32) -> f32| {
            let [_, _, positions, dims] = shape;
            let values = Distribution::Uniform(-1.0, 1.0)
                .sample(salt, shape.iter().product())
                .into_iter()
                .enumerate()
                .map(|(i, value)| sunk(i / dims % positions, i % dims, value))
                .map(|value| match element {
                    FloatKind::E4M3 => cubecl::e4m3::from_f32(value).to_f32(),
                    FloatKind::BF16 => bf16::from_f32(value).to_f32(),
                    FloatKind::F32 => value,
                    _ => f16::from_f32(value).to_f32(),
                })
                .collect();
            (values, shape)
        };
        [
            input(
                [self.batch, self.heads, self.seq_q, self.head_dim],
                1,
                self.query,
                &|_, dim, value| match (sink, dim) {
                    (Some(_), 0) => 1.,
                    _ => value,
                },
            ),
            input(
                [self.batch, self.kv_heads, self.seq_kv, self.head_dim],
                2,
                self.keys,
                &|position, dim, value| match (sink, position, dim) {
                    (Some(sink), 0, 0) => sink,
                    _ => value,
                },
            ),
            input(
                [self.batch, self.kv_heads, self.seq_kv, self.val_dim],
                3,
                self.values,
                &|position, _, value| match (sink, position) {
                    (Some(_), 0) => value / 64.,
                    (Some(_), _) => value + 1.,
                    (None, _) => value,
                },
            ),
        ]
    }

    /// The page of the pool sequence `b` holds its `i`-th page of positions in: the last first.
    fn page(&self, b: usize, i: usize, page_size: NonZeroUsize) -> usize {
        let per_sequence = self.seq_kv.div_ceil(page_size.get());
        self.batch * per_sequence - 1 - (b * per_sequence + i)
    }

    /// `values`, a side of the cache `[b, kv, s, d]`, as a pool of pages `[pages, kv, page_size,
    /// d]`, the positions past the sequences' end holding what no attention may read.
    fn pooled(
        &self,
        values: &[f32],
        [batch, heads, seq, dim]: [usize; 4],
        page_size: NonZeroUsize,
    ) -> (Vec<f32>, [usize; 4]) {
        const UNREAD: f32 = 8.0;
        let size = page_size.get();
        let pages = batch * seq.div_ceil(size);
        let mut pool = vec![UNREAD; pages * heads * size * dim];
        for b in 0..batch {
            for h in 0..heads {
                for s in 0..seq {
                    let page = self.page(b, s / size, page_size);
                    let to = ((page * heads + h) * size + s % size) * dim;
                    let from = ((b * heads + h) * seq + s) * dim;
                    pool[to..to + dim].copy_from_slice(&values[from..from + dim]);
                }
            }
        }
        (pool, [pages, heads, size, dim])
    }

    /// `table`'s cells `[b, h, q, extent]`, row-major.
    fn distance_cells(&self, table: DistanceTable) -> Vec<f32> {
        let (batch, heads, queries) = (self.batch, self.heads, self.seq_q);
        let mut cells = Vec::with_capacity(batch * heads * queries * table.extent);
        for b in 0..batch {
            for h in 0..heads {
                for i in 0..queries {
                    for d in 0..table.extent {
                        cells.push((table.cell)([b, h, i, d]));
                    }
                }
            }
        }
        cells
    }

    /// The output `[b, q, h, dv]` and the logsumexp `[b, h, q]`, `[Σ q_b, h, dv]` and
    /// `[Σ q_b, h]` for queries end to end, on the host, in `f64`, from the inputs as the device
    /// holds them, the keys and values times their side's scale. A query
    /// that sees no key writes zeros.
    fn reference(&self) -> [HostData; 2] {
        let Self {
            batch,
            heads,
            kv_heads,
            seq_q,
            seq_kv,
            head_dim,
            val_dim,
            ..
        } = *self;
        let group = heads / kv_heads;
        let [(q, _), (k, _), (v, _)] = self.inputs();
        let scale = self.scale();
        let KvScales {
            key: key_scale,
            value: value_scale,
        } = self.scales.unwrap_or(KvScales {
            key: 1.0,
            value: 1.0,
        });
        let (key_scale, value_scale) = (key_scale as f64, value_scale as f64);
        let host = HostAttention { scale };
        let rows = self.queries_before(batch);
        let mut out = vec![0f32; rows * heads * val_dim];
        let mut logsumexp = vec![0f32; rows * heads];
        for b in 0..batch {
            for h in 0..heads {
                let kv = h / group;
                let key = |j, d| k[((b * kv_heads + kv) * seq_kv + j) * head_dim + d] as f64;
                let value = |j, c| v[((b * kv_heads + kv) * seq_kv + j) * val_dim + c] as f64;
                for i in 0..self.run(b) {
                    let at = ((b * heads + h) * seq_q + i) * head_dim;
                    let query: Vec<f64> = q[at..at + head_dim].iter().map(|&x| x as f64).collect();
                    let seen: Vec<usize> = (0..seq_kv).filter(|&j| self.sees(b, h, i, j)).collect();
                    let attended = host.attend_biased(
                        &query,
                        &seen,
                        |j, d| key(j, d) * key_scale,
                        |j| self.score_bias(b, h, i, j),
                        |j, c| value(j, c) * value_scale,
                        val_dim,
                    );
                    // A query that sees no key holds the minimum value, as the routines write it.
                    let at = match self.end_to_end {
                        true => (self.queries_before(b) + i) * heads + h,
                        false => (b * heads + h) * seq_q + i,
                    };
                    logsumexp[at] = match seen.is_empty() {
                        true => f32::MIN,
                        false => attended.logsumexp as f32,
                    };
                    let row = ((self.queries_before(b) + i) * heads + h) * val_dim;
                    for (cell, attended) in out[row..row + val_dim].iter_mut().zip(attended.out) {
                        *cell = attended as f32;
                    }
                }
            }
        }
        let (out_shape, logsumexp_shape) = match self.end_to_end {
            true => (shape![rows, heads, val_dim], shape![rows, heads]),
            false => (
                shape![batch, seq_q, heads, val_dim],
                shape![batch, heads, seq_q],
            ),
        };
        [
            HostData::row_major(HostDataVec::F32(out), out_shape),
            HostData::row_major(HostDataVec::F32(logsumexp), logsumexp_shape),
        ]
    }

    /// The case's tensors on `client`, writing each query's logsumexp, its cache under its scales,
    /// the scores under its mask and its distance bias where it has them, the mask stored as `u32`
    /// cells and the table as `f32`; and the output and logsumexp they write into.
    fn tensors(&self, client: &Client) -> (AttentionTensors, TensorHandle, TensorHandle) {
        let query = ElemType::Float(self.query);
        let (keys, values) = (ElemType::Float(self.keys), ElemType::Float(self.values));
        let upload = |values: Vec<f32>, shape: Shape, element| {
            PlainTensor::from_handle(
                TestInput::builder(client.clone(), shape)
                    .dtype(element)
                    .custom(values)
                    .generate_without_host_data(),
            )
        };
        let [(q, q_shape), (k, k_shape), (v, v_shape)] = self.inputs();
        let query = match self.end_to_end {
            true => upload(
                self.laid_end_to_end(&q),
                shape![self.queries_before(self.batch), self.heads, self.head_dim],
                query,
            ),
            false => upload(q, Shape::new(q_shape), query),
        };
        let side = |values: Vec<f32>, shape: [usize; 4], element| {
            let (values, shape) = match self.page_size {
                Some(page_size) => self.pooled(&values, shape, page_size),
                None => (values, shape),
            };
            upload(values, Shape::new(shape), element)
        };
        let key = side(k, k_shape, keys);
        let value = side(v, v_shape, values);
        let lengths = match self.lengths {
            Some(lengths) => upload(
                lengths.iter().map(|&length| length as f32).collect(),
                shape![self.batch],
                u32::elem_type_native(),
            ),
            None => upload(vec![self.seq_kv as f32], shape![1], u32::elem_type_native()),
        };
        let scale = |scale: f32| upload(vec![scale], shape![1], f32::elem_type_native());
        let scales = match self.scales {
            Some(KvScales { key, value }) => CacheScales {
                key: Some(scale(key)),
                value: Some(scale(value)),
            },
            None => CacheScales::default(),
        };
        let source = KvSource::new(AttentionCache::Float {
            key,
            value,
            scales,
            blocks: None,
        });
        let source = match self.page_size {
            Some(page_size) => {
                let per_sequence = self.seq_kv.div_ceil(page_size.get());
                let table = (0..self.batch)
                    .flat_map(|b| (0..per_sequence).map(move |i| (b, i)))
                    .map(|(b, i)| self.page(b, i, page_size) as f32)
                    .collect();
                source.paged(upload(
                    table,
                    shape![self.batch, per_sequence],
                    u32::elem_type_native(),
                ))
            }
            None => source,
        };
        let element = ElemType::Float(self.query);
        let sum = f32::elem_type_native();
        let rows = self.queries_before(self.batch);
        let ((out_handle, out), (logsumexp_handle, logsumexp)) = match self.end_to_end {
            true => (
                laid_out(client, [rows, self.heads, self.val_dim], [0, 1, 2], element),
                laid_out(client, [rows, self.heads], [0, 1], sum),
            ),
            false => (
                laid_out(
                    client,
                    [self.batch, self.seq_q, self.heads, self.val_dim],
                    [0, 2, 1, 3],
                    element,
                ),
                laid_out(client, [self.batch, self.heads, self.seq_q], [0, 2, 1], sum),
            ),
        };
        let queries = match self.end_to_end {
            true => AttentionQueries::Packed {
                query,
                ends: upload(
                    (1..=self.batch)
                        .map(|b| self.queries_before(b) as f32)
                        .collect(),
                    shape![self.batch],
                    u32::elem_type_native(),
                ),
                longest: self.seq_q,
                lengths,
            },
            false => AttentionQueries::Dense { query, lengths },
        };
        let tensors = AttentionTensors::attention(
            client,
            queries,
            source,
            AttentionScoring {
                visibility: self.visibility,
                scale: ScoreScale::Custom(self.scale() as f32),
            },
            out,
        )
        .expect("the case's tensors are verified")
        .with_logsumexp(logsumexp)
        .expect("a float cache's attention writes its logsumexp");
        let tensors = match self.hidden {
            Some(hidden) => {
                let (batch, heads, queries, keys) =
                    (self.batch, self.heads, self.seq_q, self.seq_kv);
                let mut cells = Vec::with_capacity(batch * heads * queries * keys);
                for b in 0..batch {
                    for h in 0..heads {
                        for i in 0..queries {
                            for j in 0..keys {
                                cells.push(hidden([b, h, i, j]) as u32 as f32);
                            }
                        }
                    }
                }
                tensors
                    .with_mask(upload(
                        cells,
                        shape![batch, heads, queries, keys],
                        u32::elem_type_native(),
                    ))
                    .expect("the mask is a cell a score")
            }
            None => tensors,
        };
        let tensors = match self.distance_bias {
            Some(table) => tensors
                .with_distance_bias(upload(
                    self.distance_cells(table),
                    shape![self.batch, self.heads, self.seq_q, table.extent],
                    f32::elem_type_native(),
                ))
                .expect("the table is a row of distances a query"),
            None => tensors,
        };
        let Some(count) = self.lookahead else {
            return (tensors, out_handle, logsumexp_handle);
        };
        let count_rows = match self.lookahead_row_shared {
            true => 1,
            false => self.batch,
        };
        let counts = (0..count_rows)
            .flat_map(|b| (0..self.run(b)).map(move |i| count([b, i]) as f32))
            .collect();
        let shape = match self.end_to_end {
            true => shape![self.queries_before(self.batch)],
            false => shape![count_rows, self.seq_q],
        };
        let tensors = tensors
            .with_lookahead(upload(counts, shape, u32::elem_type_native()))
            .expect("the lookahead is a count a query");
        (tensors, out_handle, logsumexp_handle)
    }

    /// The query `[b, h, q, d]` as `[Σ q_b, h, d]`.
    fn laid_end_to_end(&self, query: &[f32]) -> Vec<f32> {
        let mut rows = Vec::with_capacity(query.len());
        for b in 0..self.batch {
            for i in 0..self.run(b) {
                for h in 0..self.heads {
                    let at = ((b * self.heads + h) * self.seq_q + i) * self.head_dim;
                    rows.extend_from_slice(&query[at..at + self.head_dim]);
                }
            }
        }
        rows
    }
}

/// An empty buffer shaped `shape` whose axes lie in memory in `order`, outermost first: a
/// permutation of the axes that leaves `shape` non-contiguous, so a kernel writing it as if it
/// were contiguous fails.
fn laid_out<const N: usize>(
    client: &Client,
    shape: [usize; N],
    order: [usize; N],
    element: ElemType,
) -> (TensorHandle, PlainTensor) {
    let mut strides = [0; N];
    let mut stride = 1;
    for &axis in order.iter().rev() {
        strides[axis] = stride;
        stride *= shape[axis];
    }
    let memory = client.empty(stride * element.size());
    let handle = TensorHandle::new(memory, Shape::new(shape), Strides::new(&strides), element);
    (handle.clone(), PlainTensor::from_handle(handle))
}

/// A kernel run as a strategy says on one case.
#[derive(Clone)]
pub(crate) struct ForwardCase {
    pub strategy: AttentionStrategy,
    pub case: AttentionCase,
}

impl Debug for ForwardCase {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self.strategy {
            AttentionStrategy::Specific(kernel) => write!(f, "{kernel}@lead {:?}", self.case),
            AttentionStrategy::Configured(settings) => write!(f, "{settings} {:?}", self.case),
            AttentionStrategy::Heuristic => write!(f, "heuristic {:?}", self.case),
        }
    }
}

/// An attention kernel against the host's forward.
pub(crate) struct Forward {
    kernel: AttentionKernel,
    hw: Hardware,
    /// The launches each case runs, one after another on one workspace, each into tensors of its
    /// own.
    launch_count: usize,
}

impl Forward {
    /// `kernel`, against the host.
    pub(crate) fn new(kernel: AttentionKernel) -> Self {
        Self::on_one_workspace(kernel, 1)
    }

    /// `kernel`, launched `launch_count` times on each case on one workspace, every launch
    /// against the host: a launch that leaves its workspace other than it found it fails the
    /// next.
    pub(crate) fn on_one_workspace(kernel: AttentionKernel, launch_count: usize) -> Self {
        Self {
            kernel,
            hw: Hardware::from_client(&cubecl::test_device().client()),
            launch_count,
        }
    }

    /// The kernel at its lead on each of `cases`.
    pub(crate) fn at_its_lead(&self, cases: &[AttentionCase]) -> Vec<ForwardCase> {
        let strategy = AttentionStrategy::Specific(self.kernel);
        cases
            .iter()
            .map(|&case| ForwardCase { strategy, case })
            .collect()
    }

    /// Every setting the kernel lists on the test device, on each of `cases`.
    pub(crate) fn at_every_setting(&self, cases: &[AttentionCase]) -> Vec<ForwardCase> {
        self.at(self.settings(), cases)
    }

    /// Each of `settings` on each of `cases`.
    pub(crate) fn at(
        &self,
        settings: impl IntoIterator<Item = impl Into<AttentionRoutineSettings>>,
        cases: &[AttentionCase],
    ) -> Vec<ForwardCase> {
        settings
            .into_iter()
            .flat_map(|settings| {
                let strategy = AttentionStrategy::Configured(settings.into());
                cases
                    .iter()
                    .map(move |&case| ForwardCase { strategy, case })
            })
            .collect()
    }

    /// The settings the kernel lists on the test device, its lead first.
    pub(crate) fn settings(&self) -> Vec<AttentionRoutineSettings> {
        AttentionCandidate::list(&self.hw)
            .into_iter()
            .map(|candidate| *candidate.settings())
            .filter(|settings| settings.kernel() == self.kernel)
            .collect()
    }
}

impl ScopeChecker for Forward {
    type Case = ForwardCase;

    /// Each case's outcome, and one skip where there is no case: the device lists no setting of
    /// the kernel, or none of the ones a test asks for.
    #[track_caller]
    fn check(&self, cases: impl IntoIterator<Item = Self::Case>) {
        let client = cubecl::test_device().client();
        let mut cases = cases.into_iter().peekable();
        if cases.peek().is_none() {
            let why = format!("the device lists no setting of {} to check", self.kernel);
            TestOutcome::Validated(ValidationResult::Skipped(why)).enforce();
        }
        for case in cases {
            self.outcome(&client, &case).enforce();
        }
    }

    fn launch(&self, client: &Client, case: &Self::Case) -> Result<Vec<Written>, Decline> {
        let attention = Attention::new(case.strategy);
        let launches: Vec<_> = (0..self.launch_count)
            .map(|_| case.case.tensors(client))
            .collect();
        let bytes = attention.workspace_bytes(&launches[0].0);
        let workspace = AttentionWorkspace::allocate(client, bytes);
        let mut written = Vec::with_capacity(2 * self.launch_count);
        for (index, (tensors, out, logsumexp)) in launches.into_iter().enumerate() {
            attention.execute(&tensors.with_workspace(workspace.clone()))?;
            let names = match index {
                0 => ["out", "logsumexp"],
                _ => ["out, launched again", "logsumexp, launched again"],
            };
            written.extend(
                [out, logsumexp]
                    .into_iter()
                    .zip(names)
                    .map(|(tensor, name)| Written {
                        name,
                        tensor,
                        host: HostDataType::F32,
                    }),
            );
        }
        Ok(written)
    }

    fn reference(&self, case: &Self::Case) -> Vec<HostData> {
        let reference = case.case.reference();
        (0..self.launch_count)
            .flat_map(|_| reference.clone())
            .collect()
    }

    /// `f16` inputs, and a softmax the device's `exp` takes. Over `e4m3` values the probabilities
    /// are cast to `e4m3` beside them, where the device multiplies them on its FP8 instruction:
    /// three bits of mantissa, a relative step of 2⁻⁴ on each weight, which the output carries
    /// times the values, so under the values' scale where they have one.
    fn tolerance(&self, case: &Self::Case) -> f32 {
        let scale = case.case.scales.map_or(1.0, |scales| scales.value.max(1.0));
        match (case.case.query, case.case.values) {
            (_, FloatKind::E4M3) => 2e-2 * scale,
            (FloatKind::BF16, _) => 2e-2 * scale,
            _ => 1e-2,
        }
    }
}

/// No input of a case holds the same `d` cells at two of its rows, one per batch, head and
/// position: pages, heads and batches differ too, so a routine that reads the wrong one fails.
#[test]
fn no_case_repeats_a_row_of_its_inputs() {
    let every_case: [(&str, &[AttentionCase]); 43] = [
        ("PROMPT", &[PROMPT]),
        ("PROMPT_WIDE", &[PROMPT_WIDE]),
        ("PROMPT_HEAD_DIM_256", &[PROMPT_HEAD_DIM_256]),
        ("VERIFY_HEAD_DIM_256", &[VERIFY_HEAD_DIM_256]),
        ("VERIFY_HEAD_DIM_256_FP8", &[VERIFY_HEAD_DIM_256_FP8]),
        ("DECODE_WIDE", &[DECODE_WIDE]),
        ("PROMPTS_WIDE_FP8", &PROMPTS_WIDE_FP8),
        ("PROMPT_SUNK_FP8", &[PROMPT_SUNK_FP8]),
        ("DECODES_WIDE_FP8", &DECODES_WIDE_FP8),
        ("DECODE_WIDE_BF16_FP8", &[DECODE_WIDE_BF16_FP8]),
        (
            "DECODES_WIDE_MIXED_FP8_PER_TENSOR",
            &DECODES_WIDE_MIXED_FP8_PER_TENSOR,
        ),
        ("PROMPTS_WIDE_PER_TENSOR", &PROMPTS_WIDE_PER_TENSOR),
        (
            "PROMPT_WIDE_FP8_KEYS_PER_TENSOR",
            &[PROMPT_WIDE_FP8_KEYS_PER_TENSOR],
        ),
        ("DECODES_WIDE_PER_TENSOR", &DECODES_WIDE_PER_TENSOR),
        ("PROMPTS_WIDE_PAGED", &PROMPTS_WIDE_PAGED),
        ("PROMPTS_WIDE_PAGED_FP8", &PROMPTS_WIDE_PAGED_FP8),
        ("DECODES_WIDE_PAGED", &DECODES_WIDE_PAGED),
        ("PROMPT_PAGED_F32", &[PROMPT_PAGED_F32]),
        ("PROMPTS_HEAD_DIM_256_PAGED", &PROMPTS_HEAD_DIM_256_PAGED),
        ("DECODE", &[DECODE]),
        ("DECODE_WINDOWED", &[DECODE_WINDOWED]),
        ("DECODE_WINDOWED_LONG", &[DECODE_WINDOWED_LONG]),
        ("DECODE_WINDOWED_LONG_PAGED", &[DECODE_WINDOWED_LONG_PAGED]),
        ("DECODE_WINDOWED_TINY_LONG", &[DECODE_WINDOWED_TINY_LONG]),
        ("PROMPT_WINDOWED_LONG", &[PROMPT_WINDOWED_LONG]),
        ("PROMPT_WINDOWED_LONG_PAGED", &[PROMPT_WINDOWED_LONG_PAGED]),
        ("PROMPT_WINDOWED_FIRST_LONG", &[PROMPT_WINDOWED_FIRST_LONG]),
        ("PROMPT_PLACED_FIRST", &[PROMPT_PLACED_FIRST]),
        ("PROMPT_MASKED", &[PROMPT_MASKED]),
        ("PROMPT_MASKED_PLACED_FIRST", &[PROMPT_MASKED_PLACED_FIRST]),
        ("DECODE_MASKED", &[DECODE_MASKED]),
        ("PROMPTS", &PROMPTS),
        ("DECODES", &DECODES),
        ("PROMPTS_DISTANCE", &PROMPTS_DISTANCE),
        ("DECODES_DISTANCE", &DECODES_DISTANCE),
        ("PROMPTS_WIDE_PAGED_DISTANCE", &PROMPTS_WIDE_PAGED_DISTANCE),
        ("DECODES_WIDE_PAGED_DISTANCE", &DECODES_WIDE_PAGED_DISTANCE),
        (
            "PROMPTS_WINDOWED_LONG_DISTANCE",
            &PROMPTS_WINDOWED_LONG_DISTANCE,
        ),
        (
            "DECODES_WINDOWED_LONG_DISTANCE",
            &DECODES_WINDOWED_LONG_DISTANCE,
        ),
        ("VERIFY_DISTANCE", &[VERIFY_DISTANCE]),
        ("LOOKAHEADS", &LOOKAHEADS),
        ("LOOKAHEAD_PAST_THE_WINDOW", &[LOOKAHEAD_PAST_THE_WINDOW]),
        (
            "LOOKAHEAD_OVER_UNEQUAL_RUNS",
            &[LOOKAHEAD_OVER_UNEQUAL_RUNS],
        ),
    ];
    for (name, cases) in every_case {
        for (index, case) in cases.iter().enumerate() {
            let inputs = case.inputs().into_iter().zip(["query", "key", "value"]);
            for ((values, [_, heads, positions, dim]), tensor) in inputs {
                let mut rows = HashMap::new();
                for (row, cells) in values.chunks_exact(dim).enumerate() {
                    let bits: Vec<u32> = cells.iter().map(|cell| cell.to_bits()).collect();
                    let at = [
                        row / (heads * positions),
                        row / positions % heads,
                        row % positions,
                    ];
                    if let Some(first) = rows.insert(bits, at) {
                        panic!(
                            "case {index} of {name}: the {tensor}'s row at [b, h, s] = {at:?} \
                             repeats the one at {first:?}"
                        );
                    }
                }
            }
        }
    }
}
