//! What every attention routine computes: `out = softmax(scale · q · kᵀ) · v` over the keys each
//! query sees, written `[b, q, h, dv]`, and each query's `ln Σ exp(score)` over them, `[b, h, q]`.
//! The cases are chosen to be awkward: no step of queries or keys divides them, the queries sit
//! among the keys last or first, and a mask, a distance bias and a sink's logits differ from head
//! to head.

use core::f64::consts::LN_2;
use core::fmt::Debug;
use core::num::NonZeroUsize;
use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::prelude::*;
use cubecl::tile::launch::Decline;
use cubecl::zspace::metadata::Metadata;
use cubecl::zspace::{Shape, shape};
use cubek_attention::kernels::{
    AttentionCache, AttentionLaunch, AttentionQueries, AttentionScoring, AttentionTensors,
    CacheScales, DirectAttention, KvSource, ScoreScale, SplitKeysAttention,
};
use cubek_matmul::kernels::tensor::PlainTensor;
use cubek_microkernel::attention::{AttentionVisibility, QueryPlacement};
use cubek_std::Hardware;
use cubek_std::routine::Routine;
use cubek_test_utils::{
    Distribution, HostData, HostDataType, HostDataVec, ScopeChecker, TestInput, Written,
};
use half::f16;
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
    /// A distance bias, where the case has one.
    pub distance_bias: Option<DistanceTable>,
    /// The keys each sequence attends, fewer than `seq_kv` where the cache is longer than its
    /// sequences. `None` where every sequence attends all `seq_kv`.
    pub lengths: Option<&'static [usize]>,
    /// `Some(e)` draws the first key as a model's attention sink: every query's score at it lies
    /// about `e · ln 2` above its others', whose probabilities fall about `2^-e` under its own and,
    /// where the keys are many, still hold a large share of the row's weight together. The sink's
    /// value is near zero, as a model's sink's is, and the others' lie in `[0, 2)`, so the output
    /// is what that share carries. `None` where the scores lie close.
    pub sink_exponent: Option<u32>,
    /// The logits each query takes in once with no value, where the case has them.
    pub sinks: Option<SinkRows>,
}

/// The logit with no value that query `i` of head `h` in sequence `b` takes in, in the natural
/// units of its scaled scores: `logit([b, h, i])`, or, where the logits are one a head,
/// `logit([0, h, 0])` for every query, bound as one value a head read at stride zero.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SinkRows {
    pub per_head: bool,
    pub logit: fn([usize; 3]) -> f32,
    /// The element the logits are uploaded in: one other than `f32` is converted at binding.
    pub stored: FloatKind,
}

impl SinkRows {
    /// The logit of `row` as the device holds it, rounded to the element it is stored in.
    fn at(&self, row: [usize; 3]) -> f32 {
        let logit = (self.logit)(row);
        match self.stored {
            FloatKind::F32 => logit,
            FloatKind::F16 => f16::from_f32(logit).to_f32(),
            other => unreachable!("sink logits are stored in f32 or f16, not {other:?}"),
        }
    }
}

/// Logits that differ from row to row and head to head, and lie where the scores do, a few tenths
/// either side of zero, so a routine reading another row's is caught and the output is moved by
/// every one.
pub(crate) const SINK_LOGITS: SinkRows = SinkRows {
    per_head: false,
    logit: AttentionCase::sink_ramp,
    stored: FloatKind::F32,
};

/// One logit a head, which differs from head to head, stored in `f16` so the binding converts it
/// and keeps its stride of zero.
pub(crate) const SINK_LOGITS_PER_HEAD: SinkRows = SinkRows {
    per_head: true,
    logit: AttentionCase::sink_ramp,
    stored: FloatKind::F16,
};

/// A logit far under every score, which leaves every output as it is without one.
pub(crate) const SINK_LOGITS_NEGLIGIBLE: SinkRows = SinkRows {
    per_head: false,
    logit: AttentionCase::negligible_sink,
    stored: FloatKind::F32,
};

/// A logit far over every score, which takes the whole row's weight and leaves zeros.
pub(crate) const SINK_LOGITS_DOMINANT: SinkRows = SinkRows {
    per_head: false,
    logit: AttentionCase::dominant_sink,
    stored: FloatKind::F32,
};

/// A distance bias's table: query `i` of head `h` in sequence `b` adds `cell([b, h, i, d])` to its
/// score over the key `d` positions before it, for `d` below `extent`, and nothing past it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct DistanceTable {
    pub extent: usize,
    pub cell: fn([usize; 4]) -> f32,
}

/// A table of nine distances, fewer than most queries reach back, that differs from head to head
/// and from query to query, so a routine reading another head's or query's row is caught.
pub(crate) const NINE_DISTANCES: DistanceTable = DistanceTable {
    extent: 9,
    cell: AttentionCase::ramp,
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
        queries: QueryPlacement::Last,
    },
    hidden: None,
    keys: FloatKind::F16,
    values: FloatKind::F16,
    scales: None,
    page_size: None,
    distance_bias: None,
    lengths: None,
    sink_exponent: None,
    sinks: None,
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

/// A decode step at a model's head dim: one position of the wide prompt's heads.
pub(crate) const DECODE_WIDE: AttentionCase = AttentionCase {
    seq_q: 1,
    visibility: AttentionVisibility::Attended,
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

/// The prompt of head dim 256 over a paged cache.
pub(crate) const PROMPTS_HEAD_DIM_256_PAGED: [AttentionCase; 2] = paged_caches(PROMPT_HEAD_DIM_256);

/// A single position of the same heads, which a routine walks the group of as its queries.
pub(crate) const DECODE: AttentionCase = AttentionCase {
    seq_q: 1,
    visibility: AttentionVisibility::Attended,
    ..PROMPT
};

/// A single position seeing only the last five of its keys: most of the boxes a routine splits the
/// keys into see none of them, and merge nothing.
pub(crate) const DECODE_WINDOWED: AttentionCase = AttentionCase {
    visibility: AttentionVisibility::Recent {
        window: match NonZeroUsize::new(5) {
            Some(window) => window,
            None => unreachable!(),
        },
    },
    ..DECODE
};

/// The prompt with its queries placed first among the keys: query `i` sees the keys up to `i`.
pub(crate) const PROMPT_PLACED_FIRST: AttentionCase = AttentionCase {
    visibility: AttentionVisibility::Causal {
        queries: QueryPlacement::First,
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
pub(crate) const PROMPT_DISTANCE: AttentionCase = AttentionCase {
    distance_bias: Some(NINE_DISTANCES),
    ..PROMPT
};

/// The prompt under a distance bias, its queries placed first.
pub(crate) const PROMPT_PLACED_FIRST_DISTANCE: AttentionCase = AttentionCase {
    distance_bias: Some(NINE_DISTANCES),
    ..PROMPT_PLACED_FIRST
};

/// Two prompt sequences attending fewer keys than the cache holds, each its own number, under a
/// distance bias: the bias is counted from each sequence's own end.
pub(crate) const PROMPT_LENGTHS_DISTANCE: AttentionCase = AttentionCase {
    batch: 2,
    seq_kv: 48,
    lengths: Some(&[37, 29]),
    ..PROMPT_DISTANCE
};

/// Two single positions attending fewer keys than the cache holds, each its own number, under a
/// distance bias.
pub(crate) const DECODE_LENGTHS_DISTANCE: AttentionCase = AttentionCase {
    batch: 2,
    seq_kv: 48,
    lengths: Some(&[37, 29]),
    ..DECODE_DISTANCE
};

/// The prompt seeing the six keys up to each query, under a distance bias of four of them: the
/// window and the table end at different keys.
pub(crate) const PROMPT_WINDOWED_DISTANCE: AttentionCase = AttentionCase {
    visibility: AttentionVisibility::Windowed {
        window: match NonZeroUsize::new(6) {
            Some(window) => window,
            None => unreachable!(),
        },
        queries: QueryPlacement::Last,
    },
    distance_bias: Some(DistanceTable {
        extent: 4,
        ..NINE_DISTANCES
    }),
    ..PROMPT
};

/// A single position under a distance bias, its group's heads walked as its queries.
pub(crate) const DECODE_DISTANCE: AttentionCase = AttentionCase {
    distance_bias: Some(NINE_DISTANCES),
    ..DECODE
};

/// A single position seeing its last five keys, under a distance bias of three of them.
pub(crate) const DECODE_WINDOWED_DISTANCE: AttentionCase = AttentionCase {
    distance_bias: Some(DistanceTable {
        extent: 3,
        ..NINE_DISTANCES
    }),
    ..DECODE_WINDOWED
};

/// Every prompt case under a distance bias.
pub(crate) const PROMPTS_DISTANCE: [AttentionCase; 3] = [
    PROMPT_DISTANCE,
    PROMPT_PLACED_FIRST_DISTANCE,
    PROMPT_WINDOWED_DISTANCE,
];

/// Every decode case under a distance bias.
pub(crate) const DECODES_DISTANCE: [AttentionCase; 2] = [DECODE_DISTANCE, DECODE_WINDOWED_DISTANCE];

/// The prompt under a distance bias and a mask hiding every key from one row: the row sees no
/// key, biased or not, and writes zeros.
pub(crate) const PROMPT_BLIND_ROW_DISTANCE: AttentionCase = AttentionCase {
    hidden: Some(AttentionCase::blind_row),
    ..PROMPT_DISTANCE
};

/// A single position under a distance bias and a mask hiding every key from one head.
pub(crate) const DECODE_BLIND_ROW_DISTANCE: AttentionCase = AttentionCase {
    hidden: Some(AttentionCase::blind_row),
    ..DECODE_DISTANCE
};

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

/// The prompt taking in a logit a row.
pub(crate) const PROMPT_SINKS: AttentionCase = AttentionCase {
    sinks: Some(SINK_LOGITS),
    ..PROMPT
};

/// The wide prompt taking in a logit a row, at a model's head dim.
pub(crate) const PROMPT_WIDE_SINKS: AttentionCase = AttentionCase {
    sinks: Some(SINK_LOGITS),
    ..PROMPT_WIDE
};

/// The prompt taking in one logit a head, read at stride zero along the batch and the queries.
pub(crate) const PROMPT_PER_HEAD_SINKS: AttentionCase = AttentionCase {
    sinks: Some(SINK_LOGITS_PER_HEAD),
    ..PROMPT
};

/// The prompt taking in a logit under every score.
pub(crate) const PROMPT_NEGLIGIBLE_SINKS: AttentionCase = AttentionCase {
    sinks: Some(SINK_LOGITS_NEGLIGIBLE),
    ..PROMPT
};

/// The prompt taking in a logit over every score.
pub(crate) const PROMPT_DOMINANT_SINKS: AttentionCase = AttentionCase {
    sinks: Some(SINK_LOGITS_DOMINANT),
    ..PROMPT
};

/// The prompt taking in a logit a row, its queries placed first.
pub(crate) const PROMPT_PLACED_FIRST_SINKS: AttentionCase = AttentionCase {
    sinks: Some(SINK_LOGITS),
    ..PROMPT_PLACED_FIRST
};

/// The prompt taking in a logit a row under a mask hiding every key from one row: the row sees no
/// key, and writes zeros and its logit as its logsumexp.
pub(crate) const PROMPT_BLIND_ROW_SINKS: AttentionCase = AttentionCase {
    hidden: Some(AttentionCase::blind_row),
    ..PROMPT_SINKS
};

/// The prompt taking in a logit a row beside a mask and a distance bias: the logit takes the
/// biased scores of the keys the mask leaves.
pub(crate) const PROMPT_MASKED_DISTANCE_SINKS: AttentionCase = AttentionCase {
    hidden: Some(AttentionCase::stripes),
    distance_bias: Some(NINE_DISTANCES),
    ..PROMPT_SINKS
};

/// A single position taking in a logit a head of its group, walked as its queries.
pub(crate) const DECODE_SINKS: AttentionCase = AttentionCase {
    sinks: Some(SINK_LOGITS),
    ..DECODE
};

/// A single position taking in one logit a head.
pub(crate) const DECODE_PER_HEAD_SINKS: AttentionCase = AttentionCase {
    sinks: Some(SINK_LOGITS_PER_HEAD),
    ..DECODE
};

/// A single position taking in a logit under every score.
pub(crate) const DECODE_NEGLIGIBLE_SINKS: AttentionCase = AttentionCase {
    sinks: Some(SINK_LOGITS_NEGLIGIBLE),
    ..DECODE
};

/// A single position taking in a logit over every score.
pub(crate) const DECODE_DOMINANT_SINKS: AttentionCase = AttentionCase {
    sinks: Some(SINK_LOGITS_DOMINANT),
    ..DECODE
};

/// A single position seeing its last five keys, taking in a logit a head: most boxes of keys see
/// none, and the logit is taken in once where they merge.
pub(crate) const DECODE_WINDOWED_SINKS: AttentionCase = AttentionCase {
    sinks: Some(SINK_LOGITS),
    ..DECODE_WINDOWED
};

/// A single position taking in a logit a head under a mask hiding every key from one head.
pub(crate) const DECODE_BLIND_ROW_SINKS: AttentionCase = AttentionCase {
    hidden: Some(AttentionCase::blind_row),
    ..DECODE_SINKS
};

/// A single position taking in a logit a head beside a mask and a distance bias.
pub(crate) const DECODE_MASKED_DISTANCE_SINKS: AttentionCase = AttentionCase {
    hidden: Some(AttentionCase::stripes),
    distance_bias: Some(NINE_DISTANCES),
    ..DECODE_SINKS
};

/// Every prompt case taking in logits.
pub(crate) const PROMPTS_SINKS: [AttentionCase; 8] = [
    PROMPT_SINKS,
    PROMPT_PER_HEAD_SINKS,
    PROMPT_NEGLIGIBLE_SINKS,
    PROMPT_DOMINANT_SINKS,
    PROMPT_PLACED_FIRST_SINKS,
    PROMPT_BLIND_ROW_SINKS,
    PROMPT_MASKED_DISTANCE_SINKS,
    PROMPT_WIDE_SINKS,
];

/// Every decode case taking in logits.
pub(crate) const DECODES_SINKS: [AttentionCase; 8] = [
    DECODE_SINKS,
    DECODE_PER_HEAD_SINKS,
    DECODE_NEGLIGIBLE_SINKS,
    DECODE_DOMINANT_SINKS,
    DECODE_WINDOWED_SINKS,
    DECODE_BLIND_ROW_SINKS,
    DECODE_MASKED_DISTANCE_SINKS,
    DECODE_WIDE_SINKS,
];

/// The wide decode step taking in a logit a head.
pub(crate) const DECODE_WIDE_SINKS: AttentionCase = AttentionCase {
    sinks: Some(SINK_LOGITS),
    ..DECODE_WIDE
};

/// The wide prompt taking in a logit a row over every FP8 cache.
pub(crate) const PROMPTS_WIDE_FP8_SINKS: [AttentionCase; 3] = fp8_caches(PROMPT_WIDE_SINKS);

/// The wide decode step taking in a logit a head over every FP8 cache.
pub(crate) const DECODES_WIDE_FP8_SINKS: [AttentionCase; 3] = fp8_caches(DECODE_WIDE_SINKS);

/// The wide prompt taking in a logit a row over a paged cache.
pub(crate) const PROMPTS_WIDE_PAGED_SINKS: [AttentionCase; 2] = paged_caches(PROMPT_WIDE_SINKS);

/// The wide decode step taking in a logit a head over a paged cache.
pub(crate) const DECODES_WIDE_PAGED_SINKS: [AttentionCase; 2] = paged_caches(DECODE_WIDE_SINKS);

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
    fn scale(&self) -> f64 {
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

    /// A sink's logit, in `[-1, 1.5]`, that differs from head to head and row to row.
    fn sink_ramp([batch, head, query]: [usize; 3]) -> f32 {
        ((2 * batch + 3 * head + 5 * query) % 11) as f32 / 4. - 1.
    }

    /// A logit no score comes within ten thousand of.
    fn negligible_sink(_: [usize; 3]) -> f32 {
        -1e4
    }

    /// A logit over which no score rises by ten thousand.
    fn dominant_sink(_: [usize; 3]) -> f32 {
        1e4
    }

    /// A mask hiding every key from query 0 of head 1.
    fn blind_row([_batch, head, query, _key]: [usize; 4]) -> bool {
        head == 1 && query == 0
    }

    /// The keys sequence `b` attends.
    fn attended(&self, b: usize) -> usize {
        self.lengths.map_or(self.seq_kv, |lengths| lengths[b])
    }

    /// What the score of query `i` of head `h` in sequence `b` over key `j` is summed with, where
    /// the query sees the key: its distance bias's cell at the key's distance before it, the query
    /// placed by its causal diagonal or, under any other visibility, at the last key; zero past the
    /// table's extent or where the case has no bias.
    fn score_bias(&self, b: usize, h: usize, i: usize, j: usize) -> f64 {
        let (queries, keys) = (self.seq_q, self.attended(b));
        let queries_end = match self.visibility.queries() {
            Some(QueryPlacement::First) => queries,
            Some(QueryPlacement::Last) | None => keys,
        };
        let (reach, key_end) = match self.visibility.is_causal() {
            true => (i + queries_end, j + queries),
            false => (keys, j + 1),
        };
        let biased = |table: DistanceTable| {
            let distance = reach.checked_sub(key_end)?;
            (distance < table.extent).then(|| (table.cell)([b, h, i, distance]) as f64)
        };
        self.distance_bias.and_then(biased).unwrap_or(0.0)
    }

    /// Whether query `i` of head `h` in sequence `b` sees key `j`: the queries sit among the keys
    /// as the visibility places them, the last positions or the first, and the mask hides what it
    /// hides.
    fn sees(&self, b: usize, h: usize, i: usize, j: usize) -> bool {
        let (queries, keys) = (self.seq_q, self.attended(b));
        let queries_end = match self.visibility.queries() {
            Some(QueryPlacement::First) => queries,
            Some(QueryPlacement::Last) | None => keys,
        };
        let mut seen = j < keys;
        if self.visibility.is_causal() {
            seen &= j + queries <= i + queries_end;
        }
        if let Some(window) = self.visibility.window() {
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
                    _ => f16::from_f32(value).to_f32(),
                })
                .collect();
            (values, shape)
        };
        [
            input(
                [self.batch, self.heads, self.seq_q, self.head_dim],
                1,
                FloatKind::F16,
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

    /// The logit query `i` of head `h` in sequence `b` takes in, where the case has them.
    fn sink(&self, b: usize, h: usize, i: usize) -> Option<f64> {
        self.sinks.map(|rows| {
            let row = match rows.per_head {
                true => [0, h, 0],
                false => [b, h, i],
            };
            rows.at(row) as f64
        })
    }

    /// The logits as `upload` stores them, `[b, h, q]`: one a head is read where it lies, at stride
    /// zero along the rest.
    fn sink_logits(
        &self,
        rows: SinkRows,
        upload: &impl Fn(Vec<f32>, Shape, ElemType) -> PlainTensor,
    ) -> PlainTensor {
        let (cells, held) = self.sink_cells(rows);
        let logits = upload(cells, Shape::new(held), ElemType::Float(rows.stored));
        match rows.per_head {
            true => logits.viewed(Metadata::new(
                [self.batch, self.heads, self.seq_q],
                [0, 1, 0],
            )),
            false => logits,
        }
    }

    /// The logits `[b, h, q]` row-major, or `[1, h, 1]` where they are one a head.
    fn sink_cells(&self, rows: SinkRows) -> (Vec<f32>, [usize; 3]) {
        let (batch, queries) = match rows.per_head {
            true => (1, 1),
            false => (self.batch, self.seq_q),
        };
        let mut cells = Vec::with_capacity(batch * self.heads * queries);
        for b in 0..batch {
            for h in 0..self.heads {
                for i in 0..queries {
                    cells.push(rows.at([b, h, i]));
                }
            }
        }
        (cells, [batch, self.heads, queries])
    }

    /// The output `[b, q, h, dv]` and the logsumexp `[b, h, q]` on the host, in `f64`, from the
    /// inputs as the device holds them, the keys and values times their side's scale. A query's
    /// logit, where it has one, is one more score with a value of zero. A query that sees no key
    /// writes zeros, and holds its logit as its logsumexp, or the minimum value without one.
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
        let mut out = vec![0f32; batch * seq_q * heads * val_dim];
        let mut logsumexp = vec![0f32; batch * heads * seq_q];
        for b in 0..batch {
            for h in 0..heads {
                let kv = h / group;
                for i in 0..seq_q {
                    let query = &q[((b * heads + h) * seq_q + i) * head_dim..][..head_dim];
                    let scores: Vec<Option<f64>> = (0..seq_kv)
                        .map(|j| {
                            self.sees(b, h, i, j).then(|| {
                                let key =
                                    &k[((b * kv_heads + kv) * seq_kv + j) * head_dim..][..head_dim];
                                query
                                    .iter()
                                    .zip(key)
                                    .map(|(x, y)| *x as f64 * *y as f64 * key_scale)
                                    .sum::<f64>()
                                    * scale
                                    + self.score_bias(b, h, i, j)
                            })
                        })
                        .collect();
                    let sink = self.sink(b, h, i);
                    let max = scores
                        .iter()
                        .flatten()
                        .copied()
                        .chain(sink)
                        .reduce(f64::max)
                        .unwrap_or(f64::NEG_INFINITY);
                    let total: f64 = scores
                        .iter()
                        .flatten()
                        .copied()
                        .chain(sink)
                        .map(|s| (s - max).exp())
                        .sum();
                    // A query that sees no key and takes no logit holds the minimum value, as the
                    // routines write it.
                    logsumexp[(b * heads + h) * seq_q + i] = match total > 0.0 {
                        true => (max + total.ln()) as f32,
                        false => f32::MIN,
                    };
                    for c in 0..val_dim {
                        let value: f64 = scores
                            .iter()
                            .enumerate()
                            .filter_map(|(j, s)| s.map(|s| (j, s)))
                            .map(|(j, s)| {
                                (s - max).exp()
                                    * v[((b * kv_heads + kv) * seq_kv + j) * val_dim + c] as f64
                                    * value_scale
                            })
                            .sum();
                        out[((b * seq_q + i) * heads + h) * val_dim + c] = match total > 0.0 {
                            true => (value / total) as f32,
                            false => 0.0,
                        };
                    }
                }
            }
        }
        [
            HostData::row_major(HostDataVec::F32(out), shape![batch, seq_q, heads, val_dim]),
            HostData::row_major(HostDataVec::F32(logsumexp), shape![batch, heads, seq_q]),
        ]
    }

    /// The case's tensors on `client`, asking for each query's logsumexp, its cache under its
    /// scales, the scores under its mask and its distance bias where it has them, the mask stored
    /// as `u32` cells and the table as `f32`.
    fn tensors(&self, client: &Client) -> AttentionTensors {
        let query = f16::elem_type_native();
        let (keys, values) = (ElemType::Float(self.keys), ElemType::Float(self.values));
        let upload = |values: Vec<f32>, shape: Shape, element| {
            PlainTensor::of_handle(
                TestInput::builder(client.clone(), shape)
                    .dtype(element)
                    .custom(values)
                    .generate_without_host_data(),
            )
        };
        let [(q, q_shape), (k, k_shape), (v, v_shape)] = self.inputs();
        let query = upload(q, Shape::new(q_shape), query);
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
        let source = KvSource::new(AttentionCache::Float { key, value }).scaled(scales);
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
        let tensors = AttentionTensors::attention(
            client,
            AttentionQueries::Dense { query, lengths },
            source,
            AttentionScoring {
                visibility: self.visibility,
                scale: ScoreScale::Custom(self.scale() as f32),
            },
        )
        .expect("the case's tensors are verified")
        .with_logsumexp()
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
        match self.sinks {
            Some(rows) => tensors
                .with_sinks(self.sink_logits(rows, &upload))
                .expect("the logits are one a query"),
            None => tensors,
        }
    }
}

/// A routine at one of its settings on one case.
#[derive(Clone)]
pub(crate) struct ForwardCase<S> {
    pub settings: S,
    pub case: AttentionCase,
}

impl<S: core::fmt::Display> Debug for ForwardCase<S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{} {:?}", self.settings, self.case)
    }
}

/// The settings of the routine `L` launches at.
type SettingsOf<L> = <<L as AttentionLaunch>::Routine as Routine>::Settings;

/// An attention against the host's forward.
pub(crate) struct Forward<L> {
    launched: L,
    hw: Hardware,
}

impl<R> Forward<DirectAttention<R>> {
    /// `routine`, which writes the attention, launched alone.
    pub(crate) fn new(routine: R) -> Self {
        Self::of(DirectAttention(routine))
    }
}

impl<R> Forward<SplitKeysAttention<R>> {
    /// The partial routine `partial`, then the split-keys merge.
    pub(crate) fn split_keys(partial: R) -> Self {
        Self::of(SplitKeysAttention { partial })
    }
}

impl<L> Forward<L> {
    fn of(launched: L) -> Self {
        Self {
            launched,
            hw: Hardware::from_client(&cubecl::test_device().client()),
        }
    }
}

impl<L: AttentionLaunch> Forward<L> {
    /// The routine's lead, the first setting it lists on the test device, on each of `cases`;
    /// none where the device lists none.
    pub(crate) fn at_its_lead(&self, cases: &[AttentionCase]) -> Vec<ForwardCase<SettingsOf<L>>> {
        self.at(L::Routine::settings(&self.hw).into_iter().take(1), cases)
    }

    /// Every setting the routine lists on the test device, on each of `cases`.
    pub(crate) fn at_every_setting(
        &self,
        cases: &[AttentionCase],
    ) -> Vec<ForwardCase<SettingsOf<L>>> {
        self.at(L::Routine::settings(&self.hw), cases)
    }

    /// Each of `settings` on each of `cases`.
    pub(crate) fn at(
        &self,
        settings: impl IntoIterator<Item = SettingsOf<L>>,
        cases: &[AttentionCase],
    ) -> Vec<ForwardCase<SettingsOf<L>>> {
        settings
            .into_iter()
            .flat_map(|settings| {
                cases.iter().map(move |&case| ForwardCase {
                    settings: settings.clone(),
                    case,
                })
            })
            .collect()
    }

    /// The settings the routine lists on the test device.
    pub(crate) fn settings(&self) -> Vec<SettingsOf<L>> {
        L::Routine::settings(&self.hw)
    }
}

impl<L: AttentionLaunch> ScopeChecker for Forward<L> {
    type Case = ForwardCase<SettingsOf<L>>;

    fn launch(&self, client: &Client, case: &Self::Case) -> Result<Vec<Written>, Decline> {
        let tensors = case.case.tensors(client);
        let logsumexp = tensors.logsumexp().expect("asked for");
        let out = self.launched.launch_on(&self.hw, tensors, &case.settings)?;
        Ok(vec![
            Written {
                name: "out",
                tensor: out,
                host: HostDataType::F32,
            },
            Written {
                name: "logsumexp",
                tensor: logsumexp,
                host: HostDataType::F32,
            },
        ])
    }

    fn reference(&self, case: &Self::Case) -> Vec<HostData> {
        case.case.reference().into()
    }

    /// `f16` inputs, and a softmax the device's `exp` takes. Over `e4m3` values the probabilities
    /// are cast to `e4m3` beside them, where the device multiplies them on its FP8 instruction:
    /// three bits of mantissa, a relative step of 2⁻⁴ on each weight, which the output carries
    /// times the values, so under the values' scale where they have one.
    fn tolerance(&self, case: &Self::Case) -> f32 {
        match case.case.values {
            FloatKind::E4M3 => {
                let scale = case.case.scales.map_or(1.0, |scales| scales.value.max(1.0));
                2e-2 * scale
            }
            _ => 1e-2,
        }
    }
}

/// No input of a case holds the same `d` cells at two of its rows, one per batch, head and
/// position: pages, heads and batches differ too, so a routine that reads the wrong one fails.
#[test]
fn no_case_repeats_a_row_of_its_inputs() {
    let every_case: [(&str, &[AttentionCase]); 19] = [
        ("PROMPT", &[PROMPT]),
        ("PROMPT_WIDE", &[PROMPT_WIDE]),
        ("PROMPT_HEAD_DIM_256", &[PROMPT_HEAD_DIM_256]),
        ("DECODE_WIDE", &[DECODE_WIDE]),
        ("PROMPTS_WIDE_FP8", &PROMPTS_WIDE_FP8),
        ("PROMPT_SUNK_FP8", &[PROMPT_SUNK_FP8]),
        ("DECODES_WIDE_FP8", &DECODES_WIDE_FP8),
        ("PROMPTS_WIDE_PER_TENSOR", &PROMPTS_WIDE_PER_TENSOR),
        ("DECODES_WIDE_PER_TENSOR", &DECODES_WIDE_PER_TENSOR),
        ("PROMPTS_WIDE_PAGED", &PROMPTS_WIDE_PAGED),
        ("PROMPTS_HEAD_DIM_256_PAGED", &PROMPTS_HEAD_DIM_256_PAGED),
        ("DECODE", &[DECODE]),
        ("DECODE_WINDOWED", &[DECODE_WINDOWED]),
        ("PROMPT_PLACED_FIRST", &[PROMPT_PLACED_FIRST]),
        ("PROMPT_MASKED", &[PROMPT_MASKED]),
        ("PROMPT_MASKED_PLACED_FIRST", &[PROMPT_MASKED_PLACED_FIRST]),
        ("DECODE_MASKED", &[DECODE_MASKED]),
        ("PROMPTS", &PROMPTS),
        ("DECODES", &DECODES),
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
