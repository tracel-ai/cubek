//! The tensors of one attention ([`AttentionTensors`]).

use crate::kernels::{
    ATTENTION_PACKED_UNREAD, AttentionCache, AttentionKey, AttentionPagePool, AttentionQueries,
    AttentionRoutineProblem, AttentionScoring, AttentionWorkspace, KvSource, PackedAttentionCache,
    QueryDimension, QueryLayout,
};
#[cfg(doc)]
use crate::kernels::{
    CACHE_SCALE_UNREAD, CACHE_SEQUENCES_DISAGREE, CACHE_SHAPES_DISAGREE, INDEXED_VISIBILITY_UNREAD,
    KEY_BLOCK_SPLITS_A_PAGE, KEY_BLOCKS_UNPLACED, PACKED_CACHE_UNREAD, PAGE_TABLE_UNREAD,
};
use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind, UIntKind};
use cubecl::tile::launch::Decline;
use cubecl::tune::Work;
use cubecl::zspace::metadata::Metadata;
use cubek_std::tensor::{ELEMENT_NOT_ON_DEVICE, PlainTensor};

mod admitter;
pub(crate) mod binder;

use admitter::AttentionAdmitter;

/// What a launch declines before preparing anything: an element the routines do not take, or
/// operands of two elements other than an FP8 score's.
pub const ATTENTION_ELEMENT_UNVERIFIED: Decline = Decline::Unserved {
    why: "the microkernel attention takes an f32, f16 or bf16 query, and keys and values each in \
          one of those or in e4m3",
};

/// What a packed launch declines before preparing anything: an operand packed at a width the
/// decode does not read, two, four and eight bits being the ones it does.
pub const PACKED_WIDTH_UNREAD: Decline = Decline::Unserved {
    why: "the packed attention reads operands of two, four and eight bits",
};

/// What a launch declines before preparing anything: query heads that do not split evenly over
/// the key heads.
pub const ATTENTION_GROUP_UNEVEN: Decline = Decline::Unserved {
    why: "the microkernel attention's query heads are a whole group per key head",
};

/// What a launch declines before preparing anything: queries that are no `[b, h, q, d]`, or, lying
/// end to end, no `[Σ q_b, h, d]` under `u32` ends `[b]`, or whose `d` is not what the cache's keys
/// are scored over.
pub const ATTENTION_QUERIES_UNREAD: Decline = Decline::Unserved {
    why: "queries are [b, h, q, d], or [Σ q_b, h, d] under u32 ends [b], d the keys' head dim, \
          twice it under a QJL fix-up",
};

/// What a launch declines before preparing anything: more query elements than a `u32` counts.
pub const ATTENTION_QUERIES_UNCOUNTED: Decline = Decline::Unserved {
    why: "a query's elements are counted in a u32",
};

/// What a launch declines before preparing anything: attended lengths other than one `u32`, or one
/// a sequence.
pub const ATTENTION_LENGTHS_UNREAD: Decline = Decline::Unserved {
    why: "attended lengths are u32 of rank one, one value or one a sequence",
};

/// What an attention declines when replacing the page table over keys read through an index list:
/// listed keys compose their block table at admission.
pub const ATTENTION_PAGES_OVER_LISTED_KEYS: Decline = Decline::Unserved {
    why: "keys read through an index list compose their block table at admission",
};

/// What an attention declines when replacing the page table on a cache laid out as sequences.
pub const ATTENTION_CACHE_UNPAGED: Decline = Decline::Unserved {
    why: "replacing a page table requires a cache laid out in pools of pages",
};

/// What an attention declines when replacing the page table with a tensor that is not `u32` of the
/// admitted `[b, pages_per_sequence]` shape.
pub const ATTENTION_PAGES_UNREAD: Decline = Decline::Unserved {
    why: "a replacement page table is u32 of the admitted table's [b, pages_per_sequence] shape",
};

/// What an attention declines of a mask: another shape than the scores', or queries that lie end
/// to end.
pub const ATTENTION_MASK_UNREAD: Decline = Decline::Unserved {
    why: "a mask is [b, h, q, s], one cell a score, over queries [b, h, q, d]",
};

/// What an attention declines of a distance bias: a table that is no `[b, h, q, extent]`, or
/// `[Σ q_b, h, extent]` for queries that lie end to end, of an element the routines do not read, or
/// of no distance.
pub const ATTENTION_DISTANCE_BIAS_UNREAD: Decline = Decline::Unserved {
    why: "a distance bias is [b, h, q, extent], or [Σ q_b, h, extent] for queries end to end, of \
          f32, f16 or bf16, its extent at least one",
};

/// What an attention declines of a distance bias over keys read through an index list: a listed
/// key's position is its slot in the list, not the cache's.
pub const ATTENTION_DISTANCE_BIAS_OVER_LISTED_KEYS: Decline = Decline::Unserved {
    why: "keys read through an index list have no position a distance is counted from",
};

/// What an attention declines of a distance bias over several query positions, or over queries
/// lying end to end however few, that no causal visibility places among the keys.
pub const ATTENTION_DISTANCE_BIAS_QUERIES_UNPLACED: Decline = Decline::Unserved {
    why: "a distance bias over several query positions, or queries end to end, needs a causal \
          visibility to place them",
};

/// What an attention declines of a lookahead that is no `u32` `[b, q]`, one row for every sequence
/// among them, or `[Σ q_b]` for queries that lie end to end.
pub const ATTENTION_LOOKAHEAD_UNREAD: Decline = Decline::Unserved {
    why: "a lookahead is u32, [b, q] or [1, q], or [Σ q_b] for queries end to end",
};

/// What an attention declines of a lookahead over several query positions, or over queries lying
/// end to end, that no causal visibility places among the keys.
pub const ATTENTION_LOOKAHEAD_UNPLACED: Decline = Decline::Unserved {
    why: "a lookahead over several query positions, or queries end to end, needs a causal \
          visibility to place them",
};

/// What an attention declines of a lookahead over keys read through an index list: a listed key's
/// position is its slot in the list, not the cache's.
pub const ATTENTION_LOOKAHEAD_OVER_LISTED_KEYS: Decline = Decline::Unserved {
    why: "keys read through an index list have no position a lookahead is counted from",
};

/// What an attention declines of a logsumexp: one over a packed cache, or another than `[b, h, q]`
/// (`[Σ q_b, h]` for queries end to end) in the sum's element.
pub const ATTENTION_LOGSUMEXP_UNWRITTEN: Decline = Decline::Unserved {
    why: "an attention writes its logsumexp [b, h, q], or [Σ q_b, h] for queries end to end, in \
          f32 over a float cache",
};

/// What a launch declines before preparing anything: an output of another shape or element than
/// the attention writes.
pub const ATTENTION_OUTPUT_UNWRITTEN: Decline = Decline::Unserved {
    why: "the output is [b, q, h, dv], or [Σ q_b, h, dv] for queries end to end, at the query's \
          element",
};

/// What a launch declines before preparing anything: an output or a logsumexp whose strides lay
/// two of its cells at one address, which two writers would race on. The check is sufficient, not
/// exact: dims whose strides do not nest, each past the whole of the one before, are declined even
/// where their cells lie apart.
pub const ATTENTION_OUTPUT_OVERLAPS: Decline = Decline::Unserved {
    why: "an output or a logsumexp lays each of its cells at an address of its own",
};

/// How an attention's admitted queries lie.
#[derive(Clone, Debug)]
#[expect(
    clippy::large_enum_variant,
    reason = "one per call, kept by value beside the call's other tensors"
)]
enum AdmittedQueries {
    /// `[b, h, q, d]`, every sequence its own queries.
    Dense,
    /// Every sequence's queries end to end: their `u32` cumulative counts `ends`, `[b]`, and the
    /// most queries any sequence has, which the launch covers.
    EndToEnd {
        ends: PlainTensor,
        longest_count: usize,
    },
}

/// Where the attended keys lie among the cache's positions, which the source admitted no longer
/// says once its listed blocks are read as pages.
#[derive(Clone, Copy, Debug)]
enum AdmittedKeys {
    /// Each key at its own position.
    Positions,
    /// Each key at its slot in a list of blocks.
    Listed,
}

/// The tensors of one attention on one client: the query, the cache it reads, each sequence's
/// attended length, the caller's output, and what the caller attaches beside them.
///
/// Every operand is read where it lies, by its strides: the query's heads are viewed as a group per
/// key head, `[b, kv, g, q, d]`, and the output, `[b, q, h, dv]` at the caller's strides, is
/// written through the same view. At a single position the group's heads lie along the query
/// dimension instead ([`QueryDimension`]). The problem the tensors state is read off them once,
/// at admission ([`problem`](Self::problem)).
///
/// # Guarantees
///
/// - Nothing is copied: every operand is read where it lies, and the output and the logsumexp are
///   written at the caller's strides.
/// - Where every entry of a page or block table names a page or block there is, and the ends of
///   queries lying end to end never decrease and end at their count, a launch writes the
///   attention the operands state, an attended length past the keys a sequence holds attending
///   as a length of the keys there are.
/// - Whatever the lengths, the entries and the ends hold, no launch reads or writes past an
///   operand's buffer: an entry past the pool reads its last page, a listed block past its
///   sequence's pages lies in their last page, an end past the queries' count is read as the
///   count, and a start past its end as an empty run.
/// - A decline comes before anything is allocated or launched.
#[derive(Clone)]
pub struct AttentionTensors {
    client: Client,
    /// The query as the kernel reads it, `[b, kv, g, q, d]` over the caller's buffer.
    query: PlainTensor,
    kv: KvSource,
    /// Where the keys lie among the cache's positions.
    keys: AdmittedKeys,
    /// The `u32` attended length of each sequence, `[b]`: on the device, so a captured launch
    /// replays as the cache grows.
    lengths: PlainTensor,
    /// How the queries lie: dense, or end to end.
    queries: AdmittedQueries,
    /// The output as the kernel writes it, `[b, kv, g, q, dv]` over the caller's buffer: the only
    /// form of it kept, since every launch writes through this view.
    out_view: PlainTensor,
    scoring: AttentionScoring,
    /// Each query's logsumexp as the kernel writes it, `[b, kv, g, q]` over the caller's `[b, h, q]`
    /// buffer ([`with_logsumexp`](Self::with_logsumexp)).
    logsumexp: Option<PlainTensor>,
    /// Which keys each query of each head does not see, `[b, kv, g, q, s]` over the caller's
    /// buffer as the query is ([`with_mask`](Self::with_mask)); `None` where it sees every key
    /// its visibility admits.
    mask: Option<PlainTensor>,
    /// What each seen score takes by its key's distance before its query, `[b, kv, g, q, extent]`
    /// over the caller's buffer as the query is
    /// ([`with_distance_bias`](Self::with_distance_bias)).
    distance_bias: Option<PlainTensor>,
    /// How far past its position each query sees, `[b or 1, q]`, or `[1, Σ q_b]` for queries end
    /// to end ([`with_lookahead`](Self::with_lookahead)); `None` where no query sees past itself
    /// or the visibility already admits every attended key.
    lookahead: Option<PlainTensor>,
    /// The caller's scratch memory ([`with_workspace`](Self::with_workspace)).
    workspace: Option<AttentionWorkspace>,
    /// The problem the tensors state, read off them at admission.
    problem: AttentionRoutineProblem,
}

impl core::fmt::Debug for AttentionTensors {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        // The client says nothing about the attention.
        f.debug_struct("AttentionTensors")
            .field("query", &self.query)
            .field("kv", &self.kv)
            .field("keys", &self.keys)
            .field("lengths", &self.lengths)
            .field("queries", &self.queries)
            .field("out_view", &self.out_view)
            .field("scoring", &self.scoring)
            .field("logsumexp", &self.logsumexp)
            .field("mask", &self.mask)
            .field("distance_bias", &self.distance_bias)
            .field("lookahead", &self.lookahead)
            .field("workspace", &self.workspace)
            .field("problem", &self.problem)
            .finish()
    }
}

impl AttentionTensors {
    /// Attention of `queries` over `kv`, each query scoring the keys as `scoring` says, written
    /// into `out`, `[b, q, h, dv]` at any strides, `dv` the values' head dim, or `[Σ q_b, h, dv]`
    /// where the queries lie end to end. Every way of stating an attention comes through here:
    /// [`new`](Self::new), [`paged`](Self::paged) and [`packed`](Self::packed) are this call on one
    /// kind of source. A source listing blocks of
    /// keys is read as pools of pages of one block each, its lists composed with its pages on the
    /// device once every check has passed.
    ///
    /// Where the keys carry a QJL fix-up, the query is followed along its head dim by its
    /// projection, `d` twice the cache's head dim: the keys' lines run as far, their second half
    /// the fix-up (packed codebook step reader).
    ///
    /// # Assumptions
    ///
    /// No run of queries lying end to end is longer than `longest`.
    ///
    /// # Guarantees
    ///
    /// An element the device does not run is declined by every routine, as it prepares
    /// ([`AttentionRoutineProblem::admit_on`]).
    ///
    /// # Errors
    ///
    /// [`ATTENTION_ELEMENT_UNVERIFIED`], [`PACKED_WIDTH_UNREAD`] and [`ATTENTION_GROUP_UNEVEN`]:
    /// what the routines decline whatever the device; [`INDEXED_VISIBILITY_UNREAD`],
    /// [`KEY_BLOCK_SPLITS_A_PAGE`], [`KEY_BLOCKS_UNPLACED`], [`CACHE_SHAPES_DISAGREE`],
    /// [`CACHE_SCALE_UNREAD`], [`PACKED_CACHE_UNREAD`] and [`PAGE_TABLE_UNREAD`]: sources no
    /// routine reads; a decline that a `u32` does not count the listed blocks, or a grid of one
    /// unit a listed block the device does not spawn: lists of blocks too long to compose with the
    /// pages; and [`ATTENTION_QUERIES_UNREAD`],
    /// [`ATTENTION_QUERIES_UNCOUNTED`], [`ATTENTION_LENGTHS_UNREAD`],
    /// [`CACHE_SEQUENCES_DISAGREE`], [`ATTENTION_OUTPUT_UNWRITTEN`] and
    /// [`ATTENTION_OUTPUT_OVERLAPS`]: operands that state no attention.
    pub fn attention(
        client: &Client,
        queries: AttentionQueries,
        kv: KvSource,
        scoring: AttentionScoring,
        out: PlainTensor,
    ) -> Result<Self, Decline> {
        AttentionAdmitter::new(client).admit(queries, kv, scoring, out)
    }

    /// Attention of `query` (`[b, h, q, d]`) over each sequence's first `lengths[b]` of `key`
    /// (`[b, kv, s, d]`) and `value` (`[b, kv, s, dv]`), the queries the last `q` positions of the
    /// attended keys, each scoring the keys as `scoring` says, written into `out`
    /// (`[b, q, h, dv]`): [`attention`](Self::attention) over float keys and values laid out as
    /// sequences.
    ///
    /// # Errors
    ///
    /// As [`attention`](Self::attention).
    pub fn new(
        client: &Client,
        query: PlainTensor,
        key: PlainTensor,
        value: PlainTensor,
        lengths: PlainTensor,
        scoring: AttentionScoring,
        out: PlainTensor,
    ) -> Result<Self, Decline> {
        let queries = AttentionQueries::Dense { query, lengths };
        let kv = KvSource::new(AttentionCache::float(key, value));
        Self::attention(client, queries, kv, scoring, out)
    }

    /// Attention of `query` (`[b, h, q, d]`) over each sequence's first `lengths[b]` of the keys
    /// and values `pages` lays out in two pools of pages, `key` (`[pages, kv, page_size, d]`) and
    /// `value` (`[pages, kv, page_size, dv]`) ([`KvSource::pages`]): [`attention`](Self::attention)
    /// over float keys and values in pages. Each sequence holds as many keys as its row of the
    /// table has pages.
    ///
    /// # Errors
    ///
    /// As [`attention`](Self::attention).
    #[expect(
        clippy::too_many_arguments,
        reason = "every operand of a paged attention, each its own tensor"
    )]
    pub fn paged(
        client: &Client,
        query: PlainTensor,
        key: PlainTensor,
        value: PlainTensor,
        pages: PlainTensor,
        lengths: PlainTensor,
        scoring: AttentionScoring,
        out: PlainTensor,
    ) -> Result<Self, Decline> {
        let queries = AttentionQueries::Dense { query, lengths };
        let kv = KvSource::new(AttentionCache::float(key, value)).paged(pages);
        Self::attention(client, queries, kv, scoring, out)
    }

    /// Attention of `query` (`[b, h, q, d]`) over each sequence's first `lengths[b]` of a packed
    /// cache, the queries the last `q` positions of the attended keys:
    /// [`attention`](Self::attention) over a packed cache laid out as sequences.
    ///
    /// # Errors
    ///
    /// As [`attention`](Self::attention).
    pub fn packed(
        client: &Client,
        query: PlainTensor,
        cache: PackedAttentionCache,
        lengths: PlainTensor,
        scoring: AttentionScoring,
        out: PlainTensor,
    ) -> Result<Self, Decline> {
        let queries = AttentionQueries::Dense { query, lengths };
        let kv = KvSource::new(AttentionCache::Packed(cache));
        Self::attention(client, queries, kv, scoring, out)
    }

    /// The elements the routines are verified at.
    pub const VERIFIED: [ElemType; 3] = [
        ElemType::Float(FloatKind::F32),
        ElemType::Float(FloatKind::F16),
        ElemType::Float(FloatKind::BF16),
    ];

    /// The elements a side of a cache is verified at besides [`VERIFIED`](Self::VERIFIED): an
    /// FP8 cache's, which the routines read on the device's FP8 instruction or widen as they
    /// stage it.
    pub const VERIFIED_CACHE: [ElemType; 1] = [ElemType::Float(FloatKind::E4M3)];

    /// The same attention, its launches keeping their partials, counters and converted query in
    /// `workspace` ([`AttentionWorkspace`]): a launch that keeps any declines where none is
    /// attached, or where this one is too small.
    ///
    /// # Guarantees
    ///
    /// The problem changes in the workspace's capacity alone.
    pub fn with_workspace(mut self, workspace: AttentionWorkspace) -> Self {
        self.problem.workspace = Some(workspace.capacity());
        self.workspace = Some(workspace);
        self
    }

    /// The same attention, each sequence attending `lengths[b]` keys in place of its own: `u32`,
    /// one value a sequence, or one value for all of them.
    ///
    /// # Errors
    ///
    /// [`ATTENTION_LENGTHS_UNREAD`].
    pub fn with_lengths(mut self, lengths: PlainTensor) -> Result<Self, Decline> {
        self.lengths = AttentionAdmitter::one_per_sequence(lengths, self.problem.batch_count)?;
        Ok(self)
    }

    /// The same attention, reading each sequence's pages through `pages` in place of its own:
    /// `u32` of the admitted page table's `[b, pages_per_sequence]` shape, read where it lies.
    ///
    /// # Guarantees
    ///
    /// Replaces only the page table, leaving the problem, cache pools, scales, lengths, output,
    /// workspace, and any attached mask, distance bias, lookahead, or logsumexp unchanged.
    ///
    /// # Errors
    ///
    /// [`ATTENTION_PAGES_OVER_LISTED_KEYS`] over keys read through an index list;
    /// [`ATTENTION_CACHE_UNPAGED`] over a cache laid out as sequences; and
    /// [`ATTENTION_PAGES_UNREAD`] for a table of another element or shape than the admitted one.
    pub fn with_pages(mut self, pages: PlainTensor) -> Result<Self, Decline> {
        AttentionAdmitter::admit_replacement_pages(self.keys, self.kv.pages.as_ref(), &pages)?;
        self.kv.pages = Some(pages);
        Ok(self)
    }

    /// The same end-to-end attention, each sequence ending at `ends[b]` in place of its own:
    /// `u32`, one cumulative end a sequence, read where it lies.
    ///
    /// # Assumptions
    ///
    /// `ends` resides on [`client`](Self::client), is non-decreasing, ends at `total_count`, and
    /// every sequence's run length `ends[b] - ends[b - 1]` (with `ends[-1] = 0`) is at most the
    /// admitted `longest` count.
    ///
    /// # Guarantees
    ///
    /// Replaces only the cumulative query ends, leaving the problem, cache pools, scales, pages,
    /// lengths, output, workspace, and any attached mask, distance bias, lookahead, or logsumexp
    /// unchanged.
    ///
    /// # Errors
    ///
    /// [`ATTENTION_QUERIES_UNREAD`] when the queries are not laid end to end, or when `ends` is
    /// not a rank-1 `u32` tensor of length `batch_count`.
    pub fn with_query_ends(mut self, ends: PlainTensor) -> Result<Self, Decline> {
        self.queries = AttentionAdmitter::admit_replacement_query_ends(
            &self.queries,
            self.problem.batch_count,
            ends,
        )?;
        Ok(self)
    }

    /// The same attention, query `q` of head `h` of sequence `b` not seeing key `s` where
    /// `mask[b, h, q, s]` is not zero, on top of what its visibility hides. A dim the mask does
    /// not vary along is read at stride zero, so a mask broadcast over the batch or the heads is
    /// never copied.
    ///
    /// # Assumptions
    ///
    /// The mask's element is an integer, a stored boolean among them.
    ///
    /// # Errors
    ///
    /// [`ATTENTION_MASK_UNREAD`].
    pub fn with_mask(mut self, mask: PlainTensor) -> Result<Self, Decline> {
        if let AdmittedQueries::EndToEnd { .. } = self.queries {
            return Err(ATTENTION_MASK_UNREAD);
        }
        let (batch, heads, queries) = self.problem.caller_dims();
        if mask.shape().as_slice() != [batch, heads, queries, self.kv.seq_kv()] {
            return Err(ATTENTION_MASK_UNREAD);
        }
        let group = heads / self.kv.num_kv_heads();
        let dimension = self.problem.queries.dimension();
        self.mask = Some(dimension.view(&mask, group, [0, 1, 2, 3]));
        Ok(self)
    }

    /// The same attention, its scores biased by how far each key lies before its query. `table` is
    /// `[b, h, q, extent]`, or `[Σ q_b, h, extent]` where the queries lie end to end, and is read
    /// where it lies.
    ///
    /// # Assumptions
    ///
    /// Every backward pass reads the logsumexp of an unbiased attention: it recomputes the
    /// probabilities without a bias.
    ///
    /// # Guarantees
    ///
    /// - The score of query `q` over the key `d` positions before it takes `table[b, h, q, d]` for
    ///   `d < extent`, and nothing for a farther key, after the score scale and before the softmax.
    /// - Under a causal visibility query `q` of `queries` lies at position `q + end − queries`,
    ///   `end` the attended keys where the queries are their last positions and `queries` where
    ///   they are the first; under any other, a single position lies at the last attended key.
    /// - A key a query does not see stays unseen.
    /// - The logsumexp ([`with_logsumexp`](Self::with_logsumexp)) holds the bias.
    ///
    /// # Errors
    ///
    /// [`ATTENTION_DISTANCE_BIAS_OVER_LISTED_KEYS`] over keys read through an index list;
    /// [`ATTENTION_DISTANCE_BIAS_QUERIES_UNPLACED`] over several query positions, or queries end
    /// to end, under a visibility that is not causal; [`ATTENTION_DISTANCE_BIAS_UNREAD`] for a
    /// table of another shape, or of an element the routines do not read; and [`ELEMENT_NOT_ON_DEVICE`] for one
    /// this device does not run.
    pub fn with_distance_bias(mut self, table: PlainTensor) -> Result<Self, Decline> {
        if let AdmittedKeys::Listed = self.keys {
            return Err(ATTENTION_DISTANCE_BIAS_OVER_LISTED_KEYS);
        }
        let dimension = self.problem.queries.dimension();
        if !self.scoring.visibility.is_causal() && dimension == QueryDimension::Positions {
            return Err(ATTENTION_DISTANCE_BIAS_QUERIES_UNPLACED);
        }
        if !Self::VERIFIED.contains(&table.elem()) {
            return Err(ATTENTION_DISTANCE_BIAS_UNREAD);
        }
        if !table.runs_on(&self.client) {
            return Err(ELEMENT_NOT_ON_DEVICE);
        }
        if !self.rows_a_query(&table) {
            return Err(ATTENTION_DISTANCE_BIAS_UNREAD);
        }
        let table = match &self.queries {
            AdmittedQueries::Dense => table,
            AdmittedQueries::EndToEnd { ends, .. } => AttentionAdmitter::end_to_end(table, ends)?,
        };
        let group = table.shape()[1] / self.kv.num_kv_heads();
        self.distance_bias = Some(dimension.view(&table, group, [0, 1, 2, 3]));
        Ok(self)
    }

    /// The same attention, each query also seeing as many of the attended keys past its own
    /// position as `counts` says: `u32`, `[b, q]` or `[1, q]` for one row every sequence reads, or
    /// `[Σ q_b]` where the queries lie end to end.
    ///
    /// # Assumptions
    ///
    /// - `counts` lies on [`client`](Self::client).
    /// - A backward pass reads only the logsumexp of an attention given no lookahead: it
    ///   recomputes the probabilities without one.
    ///
    /// # Guarantees
    ///
    /// - Query `q` sees the keys its visibility admits and the next `counts[b, q]` of the attended
    ///   keys: a lookahead only widens, none reaches past the attended length, and a window still
    ///   opens at the query's own position.
    /// - The logsumexp ([`with_logsumexp`](Self::with_logsumexp)) covers those keys.
    /// - A single query placed last sees every attended key already, and is not given the counts.
    ///
    /// # Errors
    ///
    /// [`ATTENTION_LOOKAHEAD_OVER_LISTED_KEYS`] over keys read through an index list;
    /// [`ATTENTION_LOOKAHEAD_UNREAD`] for counts of another element or shape; and
    /// [`ATTENTION_LOOKAHEAD_UNPLACED`] over several query positions, or queries end to end, under
    /// a visibility that is not causal.
    pub fn with_lookahead(mut self, counts: PlainTensor) -> Result<Self, Decline> {
        self.lookahead = AttentionAdmitter::admit_lookahead(&self, counts)?;
        Ok(self)
    }

    /// The same attention, writing beside its output each query's logsumexp of its scaled scores
    /// into `logsumexp`, `[b, h, q]` (`[Σ q_b, h]` where the queries lie end to end) at any
    /// strides in the sum's element: what a backward pass reads its probabilities back from. A
    /// query that sees no key holds the minimum value.
    ///
    /// # Errors
    ///
    /// [`ATTENTION_LOGSUMEXP_UNWRITTEN`]: a packed cache is read for inference, and no backward
    /// pass reads its logsumexp; and [`ATTENTION_OUTPUT_OVERLAPS`].
    pub fn with_logsumexp(mut self, logsumexp: PlainTensor) -> Result<Self, Decline> {
        if let AttentionCache::Packed(_) = self.kv.cache {
            return Err(ATTENTION_LOGSUMEXP_UNWRITTEN);
        }
        let (batch, heads, queries) = self.problem.caller_dims();
        let rows = self.query_rows();
        if logsumexp.shape().as_slice() != rows.as_slice()
            || logsumexp.elem() != AttentionRoutineProblem::SUM
        {
            return Err(ATTENTION_LOGSUMEXP_UNWRITTEN);
        }
        AttentionAdmitter::admit_unaliased(&logsumexp)?;
        // Viewed along the query dimension as the output is, a last dim one wide that the view then
        // leaves out.
        let strides = &logsumexp.binding().strides;
        let widened = match &self.queries {
            AdmittedQueries::Dense => logsumexp.viewed(Metadata::new(
                [batch, heads, queries, 1],
                [strides[0], strides[1], strides[2], 1],
            )),
            AdmittedQueries::EndToEnd { ends, .. } => AttentionAdmitter::end_to_end(
                logsumexp.viewed(Metadata::new(
                    [rows[0], heads, 1],
                    [strides[0], strides[1], 1],
                )),
                ends,
            )?,
        };
        let group = heads / self.kv.num_kv_heads();
        let view = self
            .problem
            .queries
            .dimension()
            .view(&widened, group, [0, 1, 2, 3]);
        let (shape, strides) = (&view.binding().shape, &view.binding().strides);
        let view = view.viewed(Metadata::new(shape[..4].to_vec(), strides[..4].to_vec()));
        self.logsumexp = Some(view);
        Ok(self)
    }

    /// The problem the tensors state, read off them at admission.
    pub fn problem(&self) -> &AttentionRoutineProblem {
        &self.problem
    }

    /// Geometry of the cache's page pools and page table when the attention reads through a
    /// replaceable page table, or `None` for sequence caches and keys read through an index list.
    ///
    /// # Guarantees
    ///
    /// When `Some(pool)` is returned, `pool.pool_page_count >= 1`, `pool.sequence_page_count >= 1`,
    /// `pool.page_position_count >= 1`, and `[pool.sequence_count, pool.sequence_page_count]` is
    /// the exact page-table shape accepted by [`with_pages`](Self::with_pages).
    pub fn page_pool(&self) -> Option<AttentionPagePool> {
        match self.keys {
            AdmittedKeys::Positions => self.kv.page_pool(),
            AdmittedKeys::Listed => None,
        }
    }

    /// The key of this call over the first `depth_count` keys, as its caller buckets its depth
    /// ([`AttentionKey::at_depth`]): what a caller measuring the kernels races a float call under.
    ///
    /// # Guarantees
    ///
    /// Only a float call is keyed: a packed call is no call a caller races, and runs
    /// [`AttentionStrategy::Heuristic`](crate::AttentionStrategy::Heuristic).
    ///
    /// # Errors
    ///
    /// [`ATTENTION_PACKED_UNREAD`] over a packed cache.
    pub fn key_at_depth(&self, depth_count: usize) -> Result<AttentionKey, Decline> {
        self.float_cache()?;
        Ok(AttentionKey {
            biased: self.distance_bias.is_some(),
            lookahead: self.lookahead.is_some(),
            ..AttentionKey::at_depth(
                &self.problem,
                self.scoring,
                self.mask.is_some(),
                depth_count,
            )
        })
    }

    /// What one query of each head costs over the first `depth_count` keys
    /// ([`AttentionRoutineProblem::one_query_work_at_depth`]), as a caller racing a float call
    /// weighs it.
    ///
    /// # Guarantees
    ///
    /// Counts the problem's work alone, whichever kernel serves it, as
    /// [`key_at_depth`](Self::key_at_depth) keys the same call.
    ///
    /// # Errors
    ///
    /// [`ATTENTION_PACKED_UNREAD`] over a packed cache, which no caller races.
    pub fn one_query_work_at_depth(&self, depth_count: usize) -> Result<Work, Decline> {
        self.float_cache()?;
        Ok(self.problem.one_query_work_at_depth(depth_count))
    }

    /// The client the operands live on, which a launch submits to.
    pub fn client(&self) -> &Client {
        &self.client
    }
}

#[cfg(test)]
impl AttentionTensors {
    /// These tensors with their keys read through an index list, which composing the lists needs a
    /// launch of 256 units to admit, more than some devices spawn.
    pub(super) fn with_keys_listed(mut self) -> Self {
        self.keys = AdmittedKeys::Listed;
        self
    }
}

impl AttentionTensors {
    /// The element of every count the kernels read: a length, a page, an end.
    pub(crate) const COUNTER: ElemType = ElemType::UInt(UIntKind::U32);

    /// The dims a value a query lies over: `[b, h, q]`, or `[Σ q_b, h]` where the queries lie end
    /// to end.
    fn query_rows(&self) -> Vec<usize> {
        let (batch, heads, queries) = self.problem.caller_dims();
        match self.problem.queries {
            QueryLayout::EndToEnd { total_count } => vec![total_count, heads],
            QueryLayout::Dense { .. } => vec![batch, heads, queries],
        }
    }

    /// Whether `table` holds a row of at least one cell for each query of each head:
    /// `[b, h, q, ·]`, or `[Σ q_b, h, ·]` where the queries lie end to end.
    fn rows_a_query(&self, table: &PlainTensor) -> bool {
        let rows = self.query_rows();
        table
            .shape()
            .as_slice()
            .split_last()
            .is_some_and(|(&extent, leading)| leading == rows && extent > 0)
    }

    /// Nothing, where the keys and values are a float cache.
    ///
    /// # Errors
    ///
    /// [`ATTENTION_PACKED_UNREAD`] over a packed cache.
    fn float_cache(&self) -> Result<(), Decline> {
        match self.kv.cache {
            AttentionCache::Packed(_) => Err(ATTENTION_PACKED_UNREAD),
            AttentionCache::Float { .. } => Ok(()),
        }
    }
}
