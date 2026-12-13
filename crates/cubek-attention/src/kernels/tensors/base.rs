//! The tensors of one attention ([`AttentionTensors`]).

#[cfg(doc)]
use crate::kernels::CACHE_SEQUENCES_DISAGREE;
use crate::kernels::conversion::distinct_elements;
use crate::kernels::{
    ATTENTION_PACKED_UNREAD, AttentionCache, AttentionKey, AttentionQueries,
    AttentionRoutineProblem, AttentionScoring, AttentionWorkspace, KvSource, PackedAttentionCache,
    QueryDimension, QueryLayout,
};
use cubecl::client::Client;
use cubecl::features::TypeUsage;
use cubecl::ir::{ElemType, FloatKind, UIntKind};
use cubecl::tile::launch::Decline;
use cubecl::tile::layout::ElemAlignment;
use cubecl::tune::Work;
use cubecl::zspace::metadata::Metadata;
use cubek_microkernel::attention::AttentionOperands;
use cubek_std::tensor::{ELEMENT_NOT_ON_DEVICE, PlainTensor};

pub mod binder;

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

/// What an attention declines of a mask: another shape than the scores', or queries that lie end
/// to end.
pub const ATTENTION_MASK_UNREAD: Decline = Decline::Unserved {
    why: "a mask is [b, h, q, s], one cell a score, over queries [b, h, q, d]",
};

/// What an attention declines of a logsumexp: one over a packed cache, of queries that lie end
/// to end, or another than `[b, h, q]` in the sum's element.
pub const ATTENTION_LOGSUMEXP_UNWRITTEN: Decline = Decline::Unserved {
    why: "an attention writes its logsumexp [b, h, q] in f32 over a float cache, for queries \
          [b, h, q, d]",
};

/// What a launch declines before preparing anything: an output of another shape or element than
/// the attention writes.
pub const ATTENTION_OUTPUT_UNWRITTEN: Decline = Decline::Unserved {
    why: "the output is [b, q, h, dv], or [Σ q_b, h, dv] for queries end to end, at the query's \
          element",
};

/// How an attention's admitted queries lie.
#[derive(Clone, Debug)]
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

/// The tensors of one attention on one client: the query, the cache it reads, each sequence's
/// attended length, the caller's output, and what the caller attaches beside them.
///
/// Every operand is read where it lies, by its strides: the query's heads are viewed as a group per
/// key head, `[b, kv, g, q, d]`, and the output, `[b, q, h, dv]` at the caller's strides, is
/// written through the same view. At a single position the group's heads lie along the query
/// dimension instead ([`QueryDimension`]). Nothing is copied. The problem the tensors state is
/// read off them once, at admission ([`problem`](Self::problem)).
#[derive(Clone)]
pub struct AttentionTensors {
    client: Client,
    /// The query as the kernel reads it, `[b, kv, g, q, d]` over the caller's buffer.
    query: PlainTensor,
    kv: KvSource,
    /// The `u32` attended length of each sequence, `[b]`: on the device, so a captured launch
    /// replays as the cache grows.
    lengths: PlainTensor,
    /// How the queries lie: dense, or end to end.
    queries: AdmittedQueries,
    /// The output as the kernel writes it, `[b, kv, g, q, dv]` over the caller's buffer.
    out_view: PlainTensor,
    scoring: AttentionScoring,
    /// Each query's logsumexp as the kernel writes it, `[b, kv, g, q]` over the caller's `[b, h, q]`
    /// buffer ([`with_logsumexp`](Self::with_logsumexp)).
    logsumexp: Option<PlainTensor>,
    /// Which keys each query of each head does not see, `[b, kv, g, q, s]` over the caller's
    /// buffer as the query is ([`with_mask`](Self::with_mask)); `None` where it sees every key
    /// its visibility admits.
    mask: Option<PlainTensor>,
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
            .field("lengths", &self.lengths)
            .field("queries", &self.queries)
            .field("out_view", &self.out_view)
            .field("scoring", &self.scoring)
            .field("logsumexp", &self.logsumexp)
            .field("mask", &self.mask)
            .field("workspace", &self.workspace)
            .field("problem", &self.problem)
            .finish()
    }
}

impl AttentionTensors {
    /// Attention of `queries` over `kv`, each query scoring the keys as `scoring` says, written
    /// into `out`, `[b, q, h, dv]` at any strides, `dv` the values' head dim, or `[Σ q_b, h, dv]`
    /// where the queries lie end to end. Every way of stating an attention comes through here: [`new`](Self::new), [`paged`](Self::paged) and
    /// [`packed`](Self::packed) are this call on one kind of source. A source listing blocks of
    /// keys is read as pages of one block each ([`KvSource::read_as_block_pages`]).
    ///
    /// Where the keys carry a QJL fix-up, the query is followed along its head dim by its
    /// projection, `d` twice the cache's head dim: the keys' lines run as far, their second half
    /// the fix-up ([`PackedStepReads`](cubek_microkernel::attention::plane::PackedStepReads)).
    ///
    /// # Assumptions
    ///
    /// No run of queries lying end to end is longer than `longest`.
    ///
    /// # Guarantees
    ///
    /// Where every entry of a page or block table names a page or block there is, and the ends of
    /// queries lying end to end never decrease and end at their count, a launch writes the
    /// attention the operands state, an attended length past the keys a sequence holds attending as
    /// a length of the keys there are. Whatever the lengths, the entries and the ends hold, no
    /// launch reads or writes past an operand's buffer: an entry past the pool reads its last page,
    /// a listed block past its sequence's pages lies in their last page, an end past the queries'
    /// count is read as the count, and a start past its end as an empty run. A decline comes before
    /// anything is allocated or launched.
    ///
    /// # Errors
    ///
    /// [`ATTENTION_ELEMENT_UNVERIFIED`], [`PACKED_WIDTH_UNREAD`] and [`ATTENTION_GROUP_UNEVEN`]:
    /// what the routines decline whatever the device; what [`KvSource::read_as_block_pages`]
    /// declines: sources no routine reads;
    /// [`ELEMENT_NOT_ON_DEVICE`]: an element this device's runtime does not run; and
    /// [`ATTENTION_QUERIES_UNREAD`], [`ATTENTION_QUERIES_UNCOUNTED`],
    /// [`ATTENTION_LENGTHS_UNREAD`], [`CACHE_SEQUENCES_DISAGREE`] and
    /// [`ATTENTION_OUTPUT_UNWRITTEN`]: operands that state no attention.
    pub fn attention(
        client: &Client,
        queries: AttentionQueries,
        kv: KvSource,
        scoring: AttentionScoring,
        out: PlainTensor,
    ) -> Result<Self, Decline> {
        let (query, lengths, admitted) = match queries {
            AttentionQueries::Dense { query, lengths } => (query, lengths, AdmittedQueries::Dense),
            AttentionQueries::Packed {
                query,
                ends,
                longest,
                lengths,
            } => (
                Self::end_to_end(query, &ends)?,
                lengths,
                AdmittedQueries::EndToEnd {
                    ends,
                    longest_count: longest,
                },
            ),
        };
        if query.shape().rank() != 4 {
            return Err(ATTENTION_QUERIES_UNREAD);
        }
        if u32::try_from(distinct_elements(&query)).is_err() {
            return Err(ATTENTION_QUERIES_UNCOUNTED);
        }
        let pools = kv.block_pools(scoring.visibility)?;
        match &kv.cache {
            AttentionCache::Float { key, value, .. } => {
                Self::admit_float(client, &query, key, value)?
            }
            AttentionCache::Packed(cache) => Self::admit_packed(client, &query, cache)?,
        }
        let sequences = query.shape()[0];
        kv.admit_sequences(sequences)?;
        let lengths = Self::one_per_sequence(lengths, sequences)?;
        let group = Self::group(&query, kv.num_kv_heads())?;
        Self::admit_out(&query, &out, kv.val_dim(), &admitted)?;
        let kv = kv.into_block_pages(client, pools);
        Ok(Self::assemble(
            client, query, group, kv, lengths, scoring, admitted, out,
        ))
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
    #[allow(clippy::too_many_arguments)]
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

    /// The element of every count the kernels read: a length, a page, an end.
    const COUNTER: ElemType = ElemType::UInt(UIntKind::U32);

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
        self.lengths = Self::one_per_sequence(lengths, self.problem.batch_count)?;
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

    /// The same attention, writing beside its output each query's logsumexp of its scaled scores
    /// into `logsumexp`, `[b, h, q]` at any strides in the sum's element: what a backward pass
    /// reads its probabilities back from. A query that sees no key holds the minimum value.
    ///
    /// # Errors
    ///
    /// [`ATTENTION_LOGSUMEXP_UNWRITTEN`]. A packed cache is read for inference: no backward pass
    /// reads its logsumexp.
    pub fn with_logsumexp(mut self, logsumexp: PlainTensor) -> Result<Self, Decline> {
        if let (AdmittedQueries::EndToEnd { .. }, _) | (_, AttentionCache::Packed(_)) =
            (&self.queries, &self.kv.cache)
        {
            return Err(ATTENTION_LOGSUMEXP_UNWRITTEN);
        }
        let (batch, heads, queries) = self.problem.caller_dims();
        if logsumexp.shape().as_slice() != [batch, heads, queries]
            || logsumexp.elem() != AttentionRoutineProblem::SUM
        {
            return Err(ATTENTION_LOGSUMEXP_UNWRITTEN);
        }
        // Viewed along the query dimension as the output is: a last dim one wide, then left out.
        let strides = &logsumexp.binding().strides;
        let widened = logsumexp.viewed(Metadata::new(
            [batch, heads, queries, 1],
            [strides[0], strides[1], strides[2], 1],
        ));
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
        Ok(AttentionKey::at_depth(
            &self.problem,
            self.scoring,
            self.mask.is_some(),
            depth_count,
        ))
    }

    /// What one query of each head costs over the first `depth_count` keys
    /// ([`AttentionRoutineProblem::one_query_work_at_depth`]), as a caller racing a float call
    /// weighs it.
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

impl AttentionTensors {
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

    /// `out` where it is what the attention of `query` writes, values of `value` elements: the
    /// query's batch, queries and heads, `[b, q, h, dv]`, or, where the queries lie end to end,
    /// `[Σ q_b, h, dv]`, at the query's element.
    ///
    /// # Errors
    ///
    /// [`ATTENTION_OUTPUT_UNWRITTEN`].
    fn admit_out(
        query: &PlainTensor,
        out: &PlainTensor,
        value: usize,
        admitted: &AdmittedQueries,
    ) -> Result<(), Decline> {
        let [batch, heads, queries, _] = query.shape().dims::<4>();
        let shape: &[usize] = match admitted {
            AdmittedQueries::EndToEnd { .. } => &[queries, heads, value],
            AdmittedQueries::Dense => &[batch, queries, heads, value],
        };
        if out.shape().as_slice() != shape || out.elem() != query.elem() {
            return Err(ATTENTION_OUTPUT_UNWRITTEN);
        }
        Ok(())
    }

    /// The elements of float operands, where the routines take them and `client`'s device runs
    /// them: the query in an element the device computes in, and the keys and the values each in
    /// one of those or in `e4m3` ([`VERIFIED_CACHE`](Self::VERIFIED_CACHE)), whatever the other
    /// side's, where the device stores it. A routine reads each side as stored or converted as it
    /// stages it
    /// ([`AttentionWorkItem::readings`](cubek_microkernel::attention::AttentionWorkItem::readings)),
    /// and declines a pair it reads neither way.
    ///
    /// # Errors
    ///
    /// [`ATTENTION_ELEMENT_UNVERIFIED`] and [`ELEMENT_NOT_ON_DEVICE`].
    fn admit_elements(
        client: &Client,
        query: &PlainTensor,
        key: &PlainTensor,
        value: &PlainTensor,
    ) -> Result<(), Decline> {
        Self::admit_element(client, query)?;
        for side in [key, value] {
            let verified = Self::VERIFIED.contains(&side.elem())
                || Self::VERIFIED_CACHE.contains(&side.elem());
            if !verified {
                return Err(ATTENTION_ELEMENT_UNVERIFIED);
            }
            let stored = client
                .properties()
                .features
                .type_usage(side.elem())
                .contains(TypeUsage::Buffer);
            if !stored {
                return Err(ELEMENT_NOT_ON_DEVICE);
            }
        }
        Ok(())
    }

    /// The query's element, where the routines take it and `client`'s device runs it.
    ///
    /// # Errors
    ///
    /// [`ATTENTION_ELEMENT_UNVERIFIED`] and [`ELEMENT_NOT_ON_DEVICE`].
    fn admit_element(client: &Client, query: &PlainTensor) -> Result<(), Decline> {
        if !Self::VERIFIED.contains(&query.elem()) {
            return Err(ATTENTION_ELEMENT_UNVERIFIED);
        }
        if !query.runs_on(client) {
            return Err(ELEMENT_NOT_ON_DEVICE);
        }
        Ok(())
    }

    /// Query heads per key head, of `query`'s heads over `kv_heads`, some query heads over some
    /// key heads.
    ///
    /// # Errors
    ///
    /// [`ATTENTION_GROUP_UNEVEN`].
    fn group(query: &PlainTensor, kv_heads: usize) -> Result<usize, Decline> {
        let heads = query.shape()[1];
        if kv_heads == 0 || heads == 0 || !heads.is_multiple_of(kv_heads) {
            return Err(ATTENTION_GROUP_UNEVEN);
        }
        Ok(heads / kv_heads)
    }

    /// The tensors of an attention of `query`, `group` heads a key head, over `kv`, written into
    /// `out`: the query and the output viewed along the query dimension, and the problem they
    /// state. Where `admitted` says every sequence's queries lie end to end, the output does too,
    /// `[Σ q_b, h, dv]`, viewed once a sequence as the query is, and the queries are read along
    /// their positions.
    #[allow(clippy::too_many_arguments)]
    fn assemble(
        client: &Client,
        query: PlainTensor,
        group: usize,
        kv: KvSource,
        lengths: PlainTensor,
        scoring: AttentionScoring,
        admitted: AdmittedQueries,
        out: PlainTensor,
    ) -> Self {
        let [batch, heads, queries, _] = query.shape().dims::<4>();
        let value = kv.val_dim();
        let (layout, out_plain, longest) = match &admitted {
            AdmittedQueries::Dense => (
                QueryLayout::Dense {
                    dimension: QueryDimension::new(queries, scoring.visibility),
                },
                out,
                queries,
            ),
            AdmittedQueries::EndToEnd { longest_count, .. } => {
                let strides = &out.binding().strides;
                let out_plain = out.viewed(Metadata::new(
                    [batch, queries, heads, value],
                    [0, strides[0], strides[1], strides[2]],
                ));
                (
                    QueryLayout::EndToEnd {
                        total_count: queries,
                    },
                    out_plain,
                    *longest_count,
                )
            }
        };
        let dimension = layout.dimension();
        let query = dimension.view(&query, group, [0, 1, 2, 3]);
        let out_view = dimension.view(&out_plain, group, [0, 2, 1, 3]);
        let problem = Self::stated_problem(
            &query,
            &kv,
            &out_view,
            scoring,
            layout,
            (batch, heads, longest),
        );
        Self {
            client: client.clone(),
            query,
            out_view,
            kv,
            lengths,
            queries: admitted,
            scoring,
            logsumexp: None,
            mask: None,
            workspace: None,
            problem,
        }
    }

    /// The problem of `query`, viewed `[b, kv, g, q, d]` along `layout`'s dimension, over `kv`,
    /// written into `out_view`, scored as `scoring` says, of the batch, the query heads and a
    /// sequence's queries the caller states, the longest where they lie end to end.
    fn stated_problem(
        query: &PlainTensor,
        kv: &KvSource,
        out_view: &PlainTensor,
        scoring: AttentionScoring,
        layout: QueryLayout,
        (batch, heads, queries): (usize, usize, usize),
    ) -> AttentionRoutineProblem {
        let (kv_heads, head, value) = (kv.num_kv_heads(), query.shape()[4], kv.val_dim());
        let (group, queries, visibility) =
            layout
                .dimension()
                .read(heads / kv_heads, queries, scoring.visibility);
        let start = PlainTensor::start_bytes;
        let query_elem = query.elem();
        let (key_alignment, value_alignment, key_start, value_start, key_elem, value_elem) =
            match &kv.cache {
                AttentionCache::Float { key, value, .. } => (
                    key.elem_alignment(),
                    value.elem_alignment(),
                    start(key),
                    start(value),
                    key.elem(),
                    value.elem(),
                ),
                // The decoded lines lie as dense rows of the head dim, at the query's element.
                AttentionCache::Packed(_) => (
                    ElemAlignment::dense_rows(head),
                    ElemAlignment::dense_rows(value),
                    0,
                    0,
                    query_elem,
                    query_elem,
                ),
            };
        AttentionRoutineProblem {
            batch_count: batch,
            kv_head_count: kv_heads,
            group_count: group,
            query_count: queries,
            key_count: kv.seq_kv(),
            head_dim_count: head,
            value_dim_count: value,
            visibility,
            elements: AttentionOperands {
                query: query_elem,
                key: key_elem,
                value: value_elem,
                out: out_view.elem(),
            },
            elem_alignments: AttentionOperands {
                query: query.elem_alignment(),
                key: key_alignment,
                value: value_alignment,
                out: out_view.elem_alignment(),
            },
            start_bytes: AttentionOperands {
                query: start(query),
                key: key_start,
                value: value_start,
                out: start(out_view),
            },
            cache: kv.layout(),
            queries: layout,
            workspace: None,
        }
    }

    /// `lengths` as one `u32` value per sequence, `(sequences,)`, read by stride: a `(1,)`
    /// tensor serves every sequence as a stride-0 view of its one element rather than a copy, so
    /// the kernel still reads the buffer an advance moves in place.
    ///
    /// # Errors
    ///
    /// [`ATTENTION_LENGTHS_UNREAD`].
    fn one_per_sequence(lengths: PlainTensor, sequences: usize) -> Result<PlainTensor, Decline> {
        if lengths.elem() != Self::COUNTER {
            return Err(ATTENTION_LENGTHS_UNREAD);
        }
        match lengths.shape().as_slice() {
            [1] => Ok(lengths.viewed(Metadata::new([sequences], [0]))),
            [lengths_count] if *lengths_count == sequences => Ok(lengths),
            _ => Err(ATTENTION_LENGTHS_UNREAD),
        }
    }

    /// Every sequence's queries end to end, `query` `[Σ q_b, h, d]`, viewed as a query of each
    /// sequence `ends` counts, `[b, h, Σ q_b, d]`, the batch at stride zero: each sequence's run of
    /// it is placed by its entry of `ends` as the launch binds it.
    ///
    /// # Errors
    ///
    /// [`ATTENTION_QUERIES_UNREAD`].
    fn end_to_end(query: PlainTensor, ends: &PlainTensor) -> Result<PlainTensor, Decline> {
        let (shape, strides) = (&query.binding().shape, &query.binding().strides);
        if shape.len() != 3 || ends.elem() != Self::COUNTER || ends.shape().rank() != 1 {
            return Err(ATTENTION_QUERIES_UNREAD);
        }
        Ok(query.viewed(Metadata::new(
            [ends.shape()[0], shape[1], shape[0], shape[2]],
            [0, strides[1], strides[0], strides[2]],
        )))
    }

    /// Float operands of one element the routines take and `client`'s device runs, the keys' head
    /// dim the query's.
    ///
    /// # Errors
    ///
    /// [`ATTENTION_ELEMENT_UNVERIFIED`], [`ELEMENT_NOT_ON_DEVICE`] and
    /// [`ATTENTION_QUERIES_UNREAD`].
    fn admit_float(
        client: &Client,
        query: &PlainTensor,
        key: &PlainTensor,
        value: &PlainTensor,
    ) -> Result<(), Decline> {
        Self::admit_elements(client, query, key, value)?;
        if key.shape()[3] != query.shape()[3] {
            return Err(ATTENTION_QUERIES_UNREAD);
        }
        Ok(())
    }

    /// `cache`, a packed one under `query` of an element the routines take and `client`'s device
    /// runs, the query as wide as the keys' lines.
    ///
    /// # Errors
    ///
    /// [`ATTENTION_ELEMENT_UNVERIFIED`], [`ELEMENT_NOT_ON_DEVICE`] and
    /// [`ATTENTION_QUERIES_UNREAD`].
    fn admit_packed(
        client: &Client,
        query: &PlainTensor,
        cache: &PackedAttentionCache,
    ) -> Result<(), Decline> {
        Self::admit_element(client, query)?;
        let coords = cache.coords();
        let widened = match cache.fixup {
            Some(_) => 2 * coords,
            None => coords,
        };
        if query.shape()[3] != widened {
            return Err(ATTENTION_QUERIES_UNREAD);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::kernels::test_support::attention_into;
    use crate::kernels::*;
    use core::num::NonZeroUsize;
    use cubecl::client::Client;
    use cubecl::prelude::*;
    use cubecl::tile::launch::Decline;
    use cubecl::zspace::Shape;
    use cubecl::zspace::metadata::Metadata;
    use cubek_std::tensor::PlainTensor;
    use cubek_test_utils::TestInput;

    /// The shapes of a packed test cache: its keys' words and norms `[rows, 2, 4, 1]`, its values'
    /// words and norms their own shapes, and the page table where the cache lies in pages.
    struct PackedShapes<'a> {
        pub rows: usize,
        pub value_words: &'a [usize],
        pub value_norms: &'a [usize],
        pub pages: Option<[usize; 2]>,
    }

    /// The attention of one sequence's three queries of four heads, of head dim eight, over a
    /// packed cache of four-bit keys and values of `shapes`.
    fn attend_packed(shapes: PackedShapes) -> Option<Decline> {
        let client: Client = cubecl::test_device().client();
        let tensor = |shape: &[usize], element: ElemType| {
            PlainTensor::from_handle(
                TestInput::builder(client.clone(), Shape::from(shape.to_vec()))
                    .dtype(element)
                    .zeros()
                    .generate_without_host_data(),
            )
        };
        let (f32, u32) = (f32::elem_type_native(), u32::elem_type_native());
        let operand = |words: &[usize], norms: &[usize]| PackedAttentionOperand {
            words: tensor(words, u32),
            norms: tensor(norms, f32),
            codebook: tensor(&[16], f32),
        };
        let rows = shapes.rows;
        let cache = PackedAttentionCache::new(
            operand(&[rows, 2, 4, 1], &[rows, 2, 4, 1]),
            operand(shapes.value_words, shapes.value_norms),
            KvBitWidths {
                key_bits: 4,
                value_bits: 4,
            },
            None,
        );
        let kv = KvSource::new(AttentionCache::Packed(cache));
        // A table of no column is a view of one cell, which no buffer holds empty.
        let kv = match shapes.pages {
            Some(shape) => kv.paged(tensor(&[1, 1], u32).viewed(Metadata::new(shape, [1, 1]))),
            None => kv,
        };
        let queries = AttentionQueries::Dense {
            query: tensor(&[1, 4, 3, 8], f32),
            lengths: tensor(&[1], u32),
        };
        let scoring = AttentionScoring::standard(AttentionVisibility::Attended);
        attention_into(&client, queries, kv, scoring).err()
    }

    /// Packed buffers that disagree on their positions state no cache.
    #[test]
    fn packed_buffers_of_other_positions_decline() {
        let declined = attend_packed(PackedShapes {
            rows: 1,
            value_words: &[1, 2, 8, 1],
            value_norms: &[1, 2, 8, 1],
            pages: None,
        });

        assert_eq!(declined, Some(PACKED_CACHE_UNREAD));
    }

    /// A packed operand's norms of another rank than its words' state no cache.
    #[test]
    fn packed_norms_not_of_rank_four_decline() {
        let declined = attend_packed(PackedShapes {
            rows: 1,
            value_words: &[1, 2, 4, 1],
            value_norms: &[1, 2, 4],
            pages: None,
        });

        assert_eq!(declined, Some(PACKED_CACHE_UNREAD));
    }

    /// A packed cache laid out as sequences holds one row a sequence of the query.
    #[test]
    fn packed_sequences_of_another_batch_than_the_query_decline() {
        let declined = attend_packed(PackedShapes {
            rows: 2,
            value_words: &[2, 2, 4, 1],
            value_norms: &[2, 2, 4, 1],
            pages: None,
        });

        assert_eq!(declined, Some(CACHE_SEQUENCES_DISAGREE));
    }

    /// A packed cache in pages is read through a table whose rows name pages.
    #[test]
    fn packed_pages_under_an_empty_table_row_decline() {
        let declined = attend_packed(PackedShapes {
            rows: 2,
            value_words: &[2, 2, 4, 1],
            value_norms: &[2, 2, 4, 1],
            pages: Some([1, 0]),
        });

        assert_eq!(declined, Some(PAGE_TABLE_UNREAD));
    }

    /// A tensor of `shape` and `element`, zeros.
    fn zeros(shape: &[usize], element: ElemType) -> PlainTensor {
        let client: Client = cubecl::test_device().client();
        PlainTensor::from_handle(
            TestInput::builder(client, Shape::from(shape.to_vec()))
                .dtype(element)
                .zeros()
                .generate_without_host_data(),
        )
    }

    /// The attention of one sequence's three queries of four heads over four keys of two heads, of
    /// head dim eight, float, attending `lengths`.
    fn attend(
        query: &[usize],
        value: &[usize],
        lengths: PlainTensor,
    ) -> Result<AttentionTensors, Decline> {
        let client: Client = cubecl::test_device().client();
        let f32 = f32::elem_type_native();
        let queries = AttentionQueries::Dense {
            query: zeros(query, f32),
            lengths,
        };
        let kv = KvSource::new(AttentionCache::float(
            zeros(&[1, 2, 4, 8], f32),
            zeros(value, f32),
        ));
        let scoring = AttentionScoring::standard(AttentionVisibility::Attended);
        attention_into(&client, queries, kv, scoring).map(|(tensors, _)| tensors)
    }

    const QUERY: [usize; 4] = [1, 4, 3, 8];
    const VALUE: [usize; 4] = [1, 2, 4, 8];

    fn one_length() -> PlainTensor {
        zeros(&[1], u32::elem_type_native())
    }

    #[test]
    fn a_query_not_of_rank_four_declines() {
        let declined = attend(&[4, 3, 8], &VALUE, one_length()).err();

        assert_eq!(declined, Some(ATTENTION_QUERIES_UNREAD));
    }

    #[test]
    fn a_query_of_another_head_dim_declines() {
        let declined = attend(&[1, 4, 3, 4], &VALUE, one_length()).err();

        assert_eq!(declined, Some(ATTENTION_QUERIES_UNREAD));
    }

    #[test]
    fn values_of_other_positions_than_the_keys_decline() {
        let declined = attend(&QUERY, &[1, 2, 5, 8], one_length()).err();

        assert_eq!(declined, Some(CACHE_SHAPES_DISAGREE));
    }

    #[test]
    fn a_query_of_another_batch_declines() {
        let declined = attend(&[2, 4, 3, 8], &VALUE, one_length()).err();

        assert_eq!(declined, Some(CACHE_SEQUENCES_DISAGREE));
    }

    #[test]
    fn float_lengths_decline() {
        let lengths = zeros(&[1], f32::elem_type_native());

        let declined = attend(&QUERY, &VALUE, lengths).err();

        assert_eq!(declined, Some(ATTENTION_LENGTHS_UNREAD));
    }

    #[test]
    fn lengths_of_other_sequences_decline() {
        let lengths = zeros(&[3], u32::elem_type_native());

        let declined = attend(&QUERY, &VALUE, lengths).err();

        assert_eq!(declined, Some(ATTENTION_LENGTHS_UNREAD));
    }

    #[test]
    fn a_mask_of_another_shape_than_the_scores_declines() {
        let tensors = attend(&QUERY, &VALUE, one_length()).expect("an attention");
        let mask = zeros(&[1, 4, 4, 3], u32::elem_type_native());

        let declined = tensors.with_mask(mask).err();

        assert_eq!(declined, Some(ATTENTION_MASK_UNREAD));
    }

    /// Two sequences' two queries end to end, over their float keys and values.
    fn attend_packed_queries(ends: PlainTensor) -> Result<AttentionTensors, Decline> {
        let client: Client = cubecl::test_device().client();
        let f32 = f32::elem_type_native();
        let queries = AttentionQueries::Packed {
            query: zeros(&[2, 4, 8], f32),
            ends,
            longest: 1,
            lengths: one_length(),
        };
        let kv = KvSource::new(AttentionCache::float(
            zeros(&[2, 2, 4, 8], f32),
            zeros(&[2, 2, 4, 8], f32),
        ));
        let scoring = AttentionScoring::standard(AttentionVisibility::Attended);
        attention_into(&client, queries, kv, scoring).map(|(tensors, _)| tensors)
    }

    #[test]
    fn float_ends_of_packed_queries_decline() {
        let ends = zeros(&[2], f32::elem_type_native());

        let declined = attend_packed_queries(ends).err();

        assert_eq!(declined, Some(ATTENTION_QUERIES_UNREAD));
    }

    #[test]
    fn packed_queries_take_no_mask() {
        let ends = zeros(&[2], u32::elem_type_native());
        let tensors = attend_packed_queries(ends).expect("an attention");

        let declined = tensors.with_mask(one_length()).err();

        assert_eq!(declined, Some(ATTENTION_MASK_UNREAD));
    }

    #[test]
    fn packed_queries_write_no_logsumexp() {
        let ends = zeros(&[2], u32::elem_type_native());
        let tensors = attend_packed_queries(ends).expect("an attention");

        let declined = tensors
            .with_logsumexp(zeros(&[2, 4, 2], f32::elem_type_native()))
            .err();

        assert_eq!(declined, Some(ATTENTION_LOGSUMEXP_UNWRITTEN));
    }

    /// A logsumexp is `[b, h, q]` in the sum's element.
    #[test]
    fn a_logsumexp_of_the_wrong_shape_declines() {
        let f32 = f32::elem_type_native();
        for logsumexp in [
            zeros(&[1, 4, 4], f32),
            zeros(&[1, 4, 3], u32::elem_type_native()),
        ] {
            let tensors = attend(&QUERY, &VALUE, one_length()).expect("an attention");

            let declined = tensors.with_logsumexp(logsumexp).err();

            assert_eq!(declined, Some(ATTENTION_LOGSUMEXP_UNWRITTEN));
        }
    }

    /// An output is `[b, q, h, dv]` at the query's element.
    #[test]
    fn an_output_of_the_wrong_shape_declines() {
        let client: Client = cubecl::test_device().client();
        let f32 = f32::elem_type_native();
        for out in [
            zeros(&[1, 4, 3, 8], f32),
            zeros(&[1, 3, 4, 8], u32::elem_type_native()),
        ] {
            let declined = AttentionTensors::new(
                &client,
                zeros(&QUERY, f32),
                zeros(&VALUE, f32),
                zeros(&VALUE, f32),
                one_length(),
                AttentionScoring::standard(AttentionVisibility::Attended),
                out,
            )
            .err();

            assert_eq!(declined, Some(ATTENTION_OUTPUT_UNWRITTEN));
        }
    }

    /// Lengths are one `u32` a sequence, or one for every sequence.
    #[test]
    fn a_lengths_tensor_not_one_per_sequence_declines() {
        let tensors = attend(&QUERY, &VALUE, one_length()).expect("an attention");

        let declined = tensors
            .with_lengths(zeros(&[2], u32::elem_type_native()))
            .err();

        assert_eq!(declined, Some(ATTENTION_LENGTHS_UNREAD));
    }

    /// A cache's scale is one `f32`.
    #[test]
    fn a_scale_per_key_head_declines() {
        let client: Client = cubecl::test_device().client();
        let f32 = f32::elem_type_native();
        let kv = KvSource::new(AttentionCache::Float {
            key: zeros(&[1, 2, 4, 8], f32),
            value: zeros(&VALUE, f32),
            scales: CacheScales {
                key: Some(zeros(&[2], f32)),
                value: None,
            },
            blocks: None,
        });
        let queries = AttentionQueries::Dense {
            query: zeros(&QUERY, f32),
            lengths: one_length(),
        };
        let scoring = AttentionScoring::standard(AttentionVisibility::Attended);

        let declined = attention_into(&client, queries, kv, scoring).err();

        assert_eq!(declined, Some(CACHE_SCALE_UNREAD));
    }

    /// A value of fewer coordinates than a key's leaves the output's last ones unread.
    #[test]
    fn packed_values_of_fewer_coordinates_decline() {
        let declined = attend_packed(PackedShapes {
            rows: 1,
            value_words: &[1, 2, 4, 0],
            value_norms: &[1, 2, 4, 1],
            pages: None,
        });

        assert_eq!(declined, Some(PACKED_CACHE_UNREAD));
    }

    /// A four-bit packed cache of one sequence's four keys of two heads, its value's words and norms
    /// as `break_value` leaves them.
    fn packed_cache(break_value: impl FnOnce(&mut PackedAttentionOperand)) -> PackedAttentionCache {
        let (f32, u32) = (f32::elem_type_native(), u32::elem_type_native());
        let operand = || PackedAttentionOperand {
            words: zeros(&[1, 2, 4, 1], u32),
            norms: zeros(&[1, 2, 4, 1], f32),
            codebook: zeros(&[16], f32),
        };
        let mut value = operand();
        break_value(&mut value);
        let bits = KvBitWidths {
            key_bits: 4,
            value_bits: 4,
        };
        PackedAttentionCache::new(operand(), value, bits, None)
    }

    /// The attention of one sequence's queries over `kv`.
    fn attend_over(kv: KvSource) -> Result<AttentionTensors, Decline> {
        let client: Client = cubecl::test_device().client();
        let queries = AttentionQueries::Dense {
            query: zeros(&QUERY, f32::elem_type_native()),
            lengths: one_length(),
        };
        let scoring = AttentionScoring::standard(AttentionVisibility::Attended);
        attention_into(&client, queries, kv, scoring).map(|(tensors, _)| tensors)
    }

    fn declined_packed(cache: PackedAttentionCache) -> Option<Decline> {
        attend_over(KvSource::new(AttentionCache::Packed(cache))).err()
    }

    fn float_kv() -> KvSource {
        let f32 = f32::elem_type_native();
        KvSource::new(AttentionCache::float(
            zeros(&VALUE, f32),
            zeros(&VALUE, f32),
        ))
    }

    #[test]
    fn packed_words_not_u32_decline() {
        let cache =
            packed_cache(|value| value.words = zeros(&[1, 2, 4, 1], f32::elem_type_native()));

        assert_eq!(declined_packed(cache), Some(PACKED_CACHE_UNREAD));
    }

    #[test]
    fn packed_fields_of_a_row_apart_decline() {
        let cache = packed_cache(|value| {
            let shape = [1, 2, 4, 1];
            value.words =
                zeros(&shape, u32::elem_type_native()).viewed(Metadata::new(shape, [8, 4, 1, 2]));
        });

        assert_eq!(declined_packed(cache), Some(PACKED_CACHE_UNREAD));
    }

    #[test]
    fn packed_norms_not_f32_decline() {
        let cache =
            packed_cache(|value| value.norms = zeros(&[1, 2, 4, 1], u32::elem_type_native()));

        assert_eq!(declined_packed(cache), Some(PACKED_CACHE_UNREAD));
    }

    #[test]
    fn a_codebook_short_of_its_indices_declines() {
        let cache = packed_cache(|value| value.codebook = zeros(&[15], f32::elem_type_native()));

        assert_eq!(declined_packed(cache), Some(PACKED_CACHE_UNREAD));
    }

    #[test]
    fn a_packed_width_of_three_bits_declines() {
        let cache = PackedAttentionCache {
            bits: KvBitWidths {
                key_bits: 3,
                value_bits: 4,
            },
            ..packed_cache(|_| {})
        };

        assert_eq!(declined_packed(cache), Some(PACKED_WIDTH_UNREAD));
    }

    #[test]
    fn packed_queries_of_another_head_dim_decline() {
        let client: Client = cubecl::test_device().client();
        let queries = AttentionQueries::Dense {
            query: zeros(&[1, 4, 3, 16], f32::elem_type_native()),
            lengths: one_length(),
        };
        let kv = KvSource::new(AttentionCache::Packed(packed_cache(|_| {})));
        let scoring = AttentionScoring::standard(AttentionVisibility::Attended);

        let declined = attention_into(&client, queries, kv, scoring).err();

        assert_eq!(declined, Some(ATTENTION_QUERIES_UNREAD));
    }

    #[test]
    fn a_packed_caches_logsumexp_declines() {
        let kv = KvSource::new(AttentionCache::Packed(packed_cache(|_| {})));
        let tensors = attend_over(kv).expect("an attention");

        let declined = tensors
            .with_logsumexp(zeros(&[1, 4, 3], f32::elem_type_native()))
            .err();

        assert_eq!(declined, Some(ATTENTION_LOGSUMEXP_UNWRITTEN));
    }

    /// A packed call is no call a caller races: neither its key nor its work is stated.
    #[test]
    fn a_packed_call_is_not_keyed() {
        let kv = KvSource::new(AttentionCache::Packed(packed_cache(|_| {})));
        let tensors = attend_over(kv).expect("an attention");

        assert_eq!(tensors.key_at_depth(3).err(), Some(ATTENTION_PACKED_UNREAD));
        assert_eq!(
            tensors.one_query_work_at_depth(3).err(),
            Some(ATTENTION_PACKED_UNREAD)
        );
    }

    /// Queries of `2^32` elements, views of one: a head dim at stride zero counts each.
    #[test]
    fn queries_past_a_u32_decline() {
        let query = zeros(&[1], f32::elem_type_native())
            .viewed(Metadata::new([1, 4, 1 << 27, 8], [1, 1, 1, 1]));
        let client: Client = cubecl::test_device().client();
        let queries = AttentionQueries::Dense {
            query,
            lengths: one_length(),
        };
        let scoring = AttentionScoring::standard(AttentionVisibility::Attended);
        // An output of as many values, viewed over one: the queries decline before it is read.
        let out = zeros(&[1], f32::elem_type_native())
            .viewed(Metadata::new([1, 1 << 27, 4, 8], [0, 0, 0, 0]));

        let declined =
            AttentionTensors::attention(&client, queries, float_kv(), scoring, out).err();

        assert_eq!(declined, Some(ATTENTION_QUERIES_UNCOUNTED));
    }

    #[test]
    fn a_float_page_table_declines() {
        let kv = float_kv().paged(zeros(&[1, 1], f32::elem_type_native()));

        assert_eq!(attend_over(kv).err(), Some(PAGE_TABLE_UNREAD));
    }

    #[test]
    fn a_page_table_of_other_sequences_declines() {
        let kv = float_kv().paged(zeros(&[2, 1], u32::elem_type_native()));

        assert_eq!(attend_over(kv).err(), Some(PAGE_TABLE_UNREAD));
    }

    #[test]
    fn a_block_table_of_other_sequences_declines() {
        let f32 = f32::elem_type_native();
        let kv = KvSource::new(AttentionCache::Float {
            key: zeros(&VALUE, f32),
            value: zeros(&VALUE, f32),
            scales: CacheScales::default(),
            blocks: Some(KeyBlocks {
                table: zeros(&[2, 1], u32::elem_type_native()),
                position_count: NonZeroUsize::MIN,
            }),
        });

        assert_eq!(attend_over(kv).err(), Some(PAGE_TABLE_UNREAD));
    }

    /// A key head's positions at stride zero have no block to step.
    #[test]
    fn listed_blocks_of_repeated_positions_decline() {
        let f32 = f32::elem_type_native();
        let repeated = || {
            let strides = [16, 8, 0, 1];
            zeros(&[1, 2, 1, 8], f32).viewed(Metadata::new(VALUE, strides))
        };
        let kv = KvSource::new(AttentionCache::Float {
            key: repeated(),
            value: repeated(),
            scales: CacheScales::default(),
            blocks: Some(KeyBlocks {
                table: zeros(&[1, 1], u32::elem_type_native()),
                position_count: NonZeroUsize::MIN,
            }),
        });

        assert_eq!(attend_over(kv).err(), Some(KEY_BLOCKS_UNPLACED));
    }

    /// A source listing blocks of keys is keyed as the pages of one block each the routines read,
    /// not as the cache it lists them from.
    #[test]
    fn listed_blocks_are_keyed_as_the_pages_read() {
        let client: Client = cubecl::test_device().client();
        let f32 = f32::elem_type_native();
        let block = NonZeroUsize::new(4).expect("a block holds a position");
        let kv = KvSource::new(AttentionCache::Float {
            key: zeros(&[1, 2, 32, 8], f32),
            value: zeros(&[1, 2, 32, 8], f32),
            scales: CacheScales::default(),
            blocks: Some(KeyBlocks {
                table: PlainTensor::from_u32s(&client, &[1, 3], &[5, 0, 6]),
                position_count: block,
            }),
        });
        let queries = AttentionQueries::Dense {
            query: zeros(&[1, 4, 1, 8], f32),
            lengths: PlainTensor::from_u32s(&client, &[1], &[12]),
        };
        let scoring = AttentionScoring::standard(AttentionVisibility::Attended);
        let (tensors, _) = attention_into(&client, queries, kv, scoring)
            .expect("listed blocks within a page, attended whole");

        let key = tensors.key_at_depth(12).expect("a float cache is keyed");
        assert_eq!(key.page_size, Some(4));
    }
}
