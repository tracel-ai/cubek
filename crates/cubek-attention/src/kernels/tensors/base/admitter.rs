//! How the operands of an attention are admitted into its tensors ([`AttentionAdmitter`]).

use super::{
    ATTENTION_CACHE_UNPAGED, ATTENTION_LOOKAHEAD_OVER_LISTED_KEYS, ATTENTION_LOOKAHEAD_UNPLACED,
    ATTENTION_LOOKAHEAD_UNREAD, ATTENTION_PAGES_OVER_LISTED_KEYS, ATTENTION_PAGES_UNREAD,
    AdmittedKeys, AdmittedQueries, AttentionTensors,
};
use crate::kernels::setting_launcher::AttentionSettingLauncher;
use crate::kernels::{
    ATTENTION_ELEMENT_UNVERIFIED, ATTENTION_GROUP_UNEVEN, ATTENTION_LENGTHS_UNREAD,
    ATTENTION_OUTPUT_OVERLAPS, ATTENTION_OUTPUT_UNWRITTEN, ATTENTION_QUERIES_UNCOUNTED,
    ATTENTION_QUERIES_UNREAD, AttentionCache, AttentionQueries, AttentionRoutineProblem,
    AttentionScoring, BlockPageReader, KvSource, PackedAttentionCache, QueryDimension, QueryLayout,
};
use cubecl::client::Client;
use cubecl::tile::launch::Decline;
use cubecl::tile::layout::ElemAlignment;
use cubecl::zspace::metadata::Metadata;
use cubek_compose::settings::DualContractOperands;
use cubek_std::tensor::PlainTensor;

/// Admits the operands of an attention on one client into its tensors, every check made before
/// anything is allocated or launched.
pub struct AttentionAdmitter {
    client: Client,
}

impl AttentionAdmitter {
    /// Admits operands living on `client`.
    pub fn new(client: &Client) -> Self {
        Self {
            client: client.clone(),
        }
    }

    /// The tensors of the attention of `queries` over `kv`, each query scoring the keys as
    /// `scoring` says, written into `out`: what
    /// [`AttentionTensors::attention`] states, its declines included.
    ///
    /// # Errors
    ///
    /// As [`AttentionTensors::attention`].
    pub fn admit(
        &self,
        queries: AttentionQueries,
        kv: KvSource,
        scoring: AttentionScoring,
        out: PlainTensor,
    ) -> Result<AttentionTensors, Decline> {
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
        let distinct_query_count = AttentionSettingLauncher::distinct_element_count(&query);
        if u32::try_from(distinct_query_count).is_err() {
            return Err(ATTENTION_QUERIES_UNCOUNTED);
        }
        kv.admit()?;
        match &kv.cache {
            AttentionCache::Float { key, value, .. } => Self::admit_float(&query, key, value)?,
            AttentionCache::Packed(cache) => Self::admit_packed(&query, cache)?,
        }
        let sequences = query.shape()[0];
        kv.admit_sequences(sequences)?;
        let lengths = Self::one_per_sequence(lengths, sequences)?;
        let group = Self::group(&query, kv.num_kv_heads())?;
        Self::admit_out(&query, &out, kv.val_dim(), &admitted)?;
        Self::admit_unaliased(&out)?;
        let keys = match kv.cache {
            AttentionCache::Float {
                blocks: Some(_), ..
            } => AdmittedKeys::Listed,
            AttentionCache::Float { blocks: None, .. } | AttentionCache::Packed(_) => {
                AdmittedKeys::Positions
            }
        };
        let kv = BlockPageReader::new(&self.client).read(kv, scoring.visibility)?;
        let query = (query, distinct_query_count);
        Ok(self.assemble(query, group, (kv, keys), lengths, scoring, admitted, out))
    }

    /// The lookahead `counts` as a launch of `tensors` reads them, `[b or 1, q]`, or `[1, Σ q_b]`
    /// for queries end to end; `None` for a single position of a group of heads, which sees every
    /// attended key.
    ///
    /// # Errors
    ///
    /// [`ATTENTION_LOOKAHEAD_OVER_LISTED_KEYS`], [`ATTENTION_LOOKAHEAD_UNREAD`] and
    /// [`ATTENTION_LOOKAHEAD_UNPLACED`].
    pub fn admit_lookahead(
        tensors: &AttentionTensors,
        counts: PlainTensor,
    ) -> Result<Option<PlainTensor>, Decline> {
        if let AdmittedKeys::Listed = tensors.keys {
            return Err(ATTENTION_LOOKAHEAD_OVER_LISTED_KEYS);
        }
        if counts.elem() != AttentionTensors::COUNTER {
            return Err(ATTENTION_LOOKAHEAD_UNREAD);
        }
        let (batch, _, queries) = tensors.problem.caller_dims();
        let shape = counts.shape();
        let counts = match (&tensors.queries, shape.as_slice()) {
            (AdmittedQueries::Dense, &[rows, columns])
                if (rows == batch || rows == 1) && columns == queries =>
            {
                counts
            }
            (AdmittedQueries::EndToEnd { .. }, &[total]) if total == tensors.query_rows()[0] => {
                in_one_row(counts)
            }
            _ => return Err(ATTENTION_LOOKAHEAD_UNREAD),
        };
        let dimension = tensors.problem.queries.dimension();
        if dimension == QueryDimension::GroupHeads {
            return Ok(None);
        }
        if !tensors.scoring.visibility.is_causal() {
            return Err(ATTENTION_LOOKAHEAD_UNPLACED);
        }
        Ok(Some(counts))
    }

    /// Validates a replacement page table `pages` for an admitted attention with `keys` and
    /// current table `current`.
    ///
    /// # Assumptions
    ///
    /// `current`, when `Some`, is an already-admitted rank-2 `u32` page table.
    ///
    /// # Errors
    ///
    /// [`ATTENTION_PAGES_OVER_LISTED_KEYS`], [`ATTENTION_CACHE_UNPAGED`], and
    /// [`ATTENTION_PAGES_UNREAD`].
    pub fn admit_replacement_pages(
        keys: AdmittedKeys,
        current: Option<&PlainTensor>,
        pages: &PlainTensor,
    ) -> Result<(), Decline> {
        if matches!(keys, AdmittedKeys::Listed) {
            return Err(ATTENTION_PAGES_OVER_LISTED_KEYS);
        }
        let Some(admitted) = current else {
            return Err(ATTENTION_CACHE_UNPAGED);
        };
        if pages.elem() != AttentionTensors::COUNTER || pages.shape() != admitted.shape() {
            return Err(ATTENTION_PAGES_UNREAD);
        }
        Ok(())
    }

    /// Validates a replacement cumulative query-ends tensor `ends` for an admitted end-to-end
    /// attention with `queries` and `batch_count` sequences, returning the updated
    /// [`AdmittedQueries`] with its admitted `longest_count` preserved.
    ///
    /// # Errors
    ///
    /// [`ATTENTION_QUERIES_UNREAD`].
    pub fn admit_replacement_query_ends(
        queries: &AdmittedQueries,
        batch_count: usize,
        ends: PlainTensor,
    ) -> Result<AdmittedQueries, Decline> {
        let &AdmittedQueries::EndToEnd { longest_count, .. } = queries else {
            return Err(ATTENTION_QUERIES_UNREAD);
        };
        if ends.elem() != AttentionTensors::COUNTER || ends.shape().as_slice() != [batch_count] {
            return Err(ATTENTION_QUERIES_UNREAD);
        }
        Ok(AdmittedQueries::EndToEnd {
            ends,
            longest_count,
        })
    }

    /// `lengths` as one `u32` value per sequence, `(sequences,)`, read by stride: a `(1,)`
    /// tensor serves every sequence as a stride-0 view of its one element rather than a copy, so
    /// the kernel still reads the buffer an advance moves in place.
    ///
    /// # Errors
    ///
    /// [`ATTENTION_LENGTHS_UNREAD`].
    pub fn one_per_sequence(
        lengths: PlainTensor,
        sequences: usize,
    ) -> Result<PlainTensor, Decline> {
        if lengths.elem() != AttentionTensors::COUNTER {
            return Err(ATTENTION_LENGTHS_UNREAD);
        }
        match lengths.shape().as_slice() {
            [1] => Ok(lengths.viewed(Metadata::new([sequences], [0]))),
            [lengths_count] if *lengths_count == sequences => Ok(lengths),
            _ => Err(ATTENTION_LENGTHS_UNREAD),
        }
    }

    /// Rows of every sequence's queries end to end, `rows` `[Σ q_b, h, x]`, the query or a table of
    /// a row a query, viewed once for each sequence `ends` counts, `[b, h, Σ q_b, x]`, the batch at
    /// stride zero: each sequence's run of it is placed by its entry of `ends` as the launch binds
    /// it.
    ///
    /// # Errors
    ///
    /// [`ATTENTION_QUERIES_UNREAD`].
    pub fn end_to_end(rows: PlainTensor, ends: &PlainTensor) -> Result<PlainTensor, Decline> {
        let (shape, strides) = (&rows.binding().shape, &rows.binding().strides);
        if shape.len() != 3 || ends.elem() != AttentionTensors::COUNTER || ends.shape().rank() != 1
        {
            return Err(ATTENTION_QUERIES_UNREAD);
        }
        Ok(rows.viewed(Metadata::new(
            [ends.shape()[0], shape[1], shape[0], shape[2]],
            [0, strides[1], strides[0], strides[2]],
        )))
    }

    /// Nothing, where no two cells of `tensor` lie at one address: its dims of more than one
    /// element, by stride, each step at least past the whole of the dim before.
    ///
    /// # Guarantees
    ///
    /// A sufficient check, not an exact one: a layout whose dims do not nest by stride is declined,
    /// even where its cells lie apart.
    ///
    /// # Errors
    ///
    /// [`ATTENTION_OUTPUT_OVERLAPS`].
    pub fn admit_unaliased(tensor: &PlainTensor) -> Result<(), Decline> {
        let binding = tensor.binding();
        let mut dims: Vec<(usize, usize)> = binding
            .strides
            .iter()
            .copied()
            .zip(binding.shape.iter().copied())
            .filter(|&(_, extent)| extent > 1)
            .collect();
        dims.sort_unstable();
        dims.into_iter()
            .try_fold(1, |reach, (stride, extent)| match stride >= reach {
                true => Ok(stride * extent),
                false => Err(ATTENTION_OUTPUT_OVERLAPS),
            })
            .map(|_| ())
    }
}

impl AttentionAdmitter {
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

    /// The elements of float operands, where the routines take them: the query in one of
    /// [`VERIFIED`](AttentionTensors::VERIFIED), and the keys and the values each in one of those
    /// or in `e4m3` ([`VERIFIED_CACHE`](AttentionTensors::VERIFIED_CACHE)), whatever the other
    /// side's. A routine reads each side as stored or converted as it stages it,
    /// and declines a pair it reads neither way, or an element its device does not run
    /// ([`AttentionRoutineProblem::admit_on`]).
    ///
    /// # Errors
    ///
    /// [`ATTENTION_ELEMENT_UNVERIFIED`].
    fn admit_elements(
        query: &PlainTensor,
        key: &PlainTensor,
        value: &PlainTensor,
    ) -> Result<(), Decline> {
        Self::admit_element(query)?;
        for side in [key, value] {
            let verified = AttentionTensors::VERIFIED.contains(&side.elem())
                || AttentionTensors::VERIFIED_CACHE.contains(&side.elem());
            if !verified {
                return Err(ATTENTION_ELEMENT_UNVERIFIED);
            }
        }
        Ok(())
    }

    /// The query's element, where the routines take it.
    ///
    /// # Errors
    ///
    /// [`ATTENTION_ELEMENT_UNVERIFIED`].
    fn admit_element(query: &PlainTensor) -> Result<(), Decline> {
        match AttentionTensors::VERIFIED.contains(&query.elem()) {
            true => Ok(()),
            false => Err(ATTENTION_ELEMENT_UNVERIFIED),
        }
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

    /// The tensors of an attention of `query`, of the distinct elements counted beside it, `group`
    /// heads a key head, over `kv`, written into `out`: the query and the output viewed along the
    /// query dimension, and the problem they state. Where `admitted` says every sequence's queries
    /// lie end to end, the output does too, `[Σ q_b, h, dv]`, viewed once a sequence as the query
    /// is, and the queries are read along their positions.
    #[expect(
        clippy::too_many_arguments,
        reason = "every admitted operand of the call, each consumed into the tensors"
    )]
    fn assemble(
        &self,
        (query, distinct_query_count): (PlainTensor, usize),
        group: usize,
        (kv, keys): (KvSource, AdmittedKeys),
        lengths: PlainTensor,
        scoring: AttentionScoring,
        admitted: AdmittedQueries,
        out: PlainTensor,
    ) -> AttentionTensors {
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
                Self::end_to_end_layout(out, batch, queries, heads, value, *longest_count)
            }
        };
        let dimension = layout.dimension();
        let query = dimension.view(&query, group, [0, 1, 2, 3]);
        let out_view = dimension.view(&out_plain, group, [0, 2, 1, 3]);
        let problem = Self::stated_problem(
            (&query, distinct_query_count),
            &kv,
            &out_view,
            scoring,
            layout,
            (batch, heads, longest),
        );
        AttentionTensors {
            client: self.client.clone(),
            query,
            out_view,
            kv,
            keys,
            lengths,
            queries: admitted,
            scoring,
            logsumexp: None,
            mask: None,
            distance_bias: None,
            lookahead: None,
            workspace: None,
            problem,
        }
    }

    /// The query layout, broadcast output view and longest sequence count for queries lying end to
    /// end.
    fn end_to_end_layout(
        out: PlainTensor,
        batch: usize,
        queries: usize,
        heads: usize,
        value: usize,
        longest_count: usize,
    ) -> (QueryLayout, PlainTensor, usize) {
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
            longest_count,
        )
    }

    /// The problem of `query`, viewed `[b, kv, g, q, d]` along `layout`'s dimension, of the
    /// distinct elements counted beside it, over `kv`, written into `out_view`, scored as
    /// `scoring` says, of the batch, the query heads and a sequence's queries the caller states,
    /// the longest where they lie end to end.
    fn stated_problem(
        (query, distinct_query_count): (&PlainTensor, usize),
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
            elements: DualContractOperands {
                lhs: query_elem,
                rhs0: key_elem,
                rhs1: value_elem,
                out: out_view.elem(),
            },
            elem_alignments: DualContractOperands {
                lhs: query.elem_alignment(),
                rhs0: key_alignment,
                rhs1: value_alignment,
                out: out_view.elem_alignment(),
            },
            start_bytes: DualContractOperands {
                lhs: start(query),
                rhs0: key_start,
                rhs1: value_start,
                out: start(out_view),
            },
            cache: kv.layout(),
            queries: layout,
            distinct_query_count,
            workspace: None,
        }
    }

    /// Float operands of elements the routines take, the keys' head dim the query's.
    ///
    /// # Errors
    ///
    /// [`ATTENTION_ELEMENT_UNVERIFIED`] and [`ATTENTION_QUERIES_UNREAD`].
    fn admit_float(
        query: &PlainTensor,
        key: &PlainTensor,
        value: &PlainTensor,
    ) -> Result<(), Decline> {
        Self::admit_elements(query, key, value)?;
        if key.shape()[3] != query.shape()[3] {
            return Err(ATTENTION_QUERIES_UNREAD);
        }
        Ok(())
    }

    /// `cache`, a packed one under `query` of an element the routines take, the query as wide as
    /// the keys' lines.
    ///
    /// # Errors
    ///
    /// [`ATTENTION_ELEMENT_UNVERIFIED`] and [`ATTENTION_QUERIES_UNREAD`].
    fn admit_packed(query: &PlainTensor, cache: &PackedAttentionCache) -> Result<(), Decline> {
        Self::admit_element(query)?;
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

/// The `[total]` counts as one row of `total` columns.
fn in_one_row(counts: PlainTensor) -> PlainTensor {
    let (total, stride) = (counts.shape()[0], counts.binding().strides[0]);
    counts.viewed(Metadata::new([1, total], [0, stride]))
}
