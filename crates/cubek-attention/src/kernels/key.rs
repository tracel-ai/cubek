//! How an attention is told apart from another, for a caller that measures the routines and for
//! the candidates it measures.
//!
//! A key describes the *problem*: the head shape, the extents, which keys a query sees and the
//! scale its scores take. One key serves a prompt, a chunk of one and a decode step, and each
//! routine reads the problem it serves off it ([`AttentionRoutineProblem`]). It reads the key
//! alone, because the key is the whole of what cubecl hands a priority function.

use crate::kernels::{
    ATTENTION_GROUP_UNEVEN, AttentionCacheLayout, AttentionRoutineProblem, AttentionScoring,
    AttentionVisibility, AttentionWorkspaceBytes, PackedLayout, QueryLayout, ScoreScale,
};
use cubecl::ir::ElemType;
use cubecl::tile::launch::Decline;
use cubecl::tile::layout::ElemAlignment;
use cubecl::{self as cubecl, AutotuneKey};
use cubek_compose::settings::DualContractOperands;
use serde::{Deserialize, Serialize};

/// The elements an [`AttentionKey`]'s operands are read in: the query's, which the output is
/// written in, and the keys' and the values' each its own.
#[derive(Hash, Eq, PartialEq, Debug, Clone, Copy, Serialize, Deserialize)]
pub struct AttentionKeyElements {
    pub query: ElemType,
    pub key: ElemType,
    pub value: ElemType,
}

impl AttentionKeyElements {
    /// Every operand in `elem`.
    pub fn one(elem: ElemType) -> Self {
        Self {
            query: elem,
            key: elem,
            value: elem,
        }
    }
}

/// What makes two attentions want the same kernel.
///
/// The head shape is **exact**: it is fixed by the model config, and the GQA ratio decides how
/// much a routine reads each key for. The queries, the keys and the batch are bucketed: they are
/// the dimensions a prompt and a cache vary freely, and where the crossovers between kernels live.
///
/// **The queries and the keys are bucketed in powers of two, whatever the autotune level**
/// ([`positions_bucket`](Self::positions_bucket)). A caller buckets its depth in powers of two and
/// prefills in chunks of a power of two, so the bucket's extents are the ones its calls run.
/// cubecl's anchor rounds in powers of 1.5 at the extensive level: a chunk of 512 queries would be
/// keyed with calls of 657, a second box of 145 queries it does not run.
///
/// **The keys are the depth the caller states, never a cache's capacity.** How many positions
/// each sequence attends lives on device, so that every call of one bucket replays the same
/// launch; the caller states the call's depth on the host, at its own bucket
/// ([`at_depth`](Self::at_depth)). A prompt into an empty cache and a chunk deep into a long one
/// are keyed apart, and a cache's buffers may be any size.
///
/// # Guarantees
///
/// A key built by [`at_depth`](Self::at_depth) from the problem a key states, at the key's own
/// scoring, mask and keys, is that key, but for [`biased`](Self::biased), which it leaves unset.
#[derive(Hash, Eq, PartialEq, Debug, Clone, Serialize, Deserialize, AutotuneKey)]
pub struct AttentionKey {
    /// The element each operand is read in: a cache's keys and values may each be stored in
    /// another than the query's, which a routine reads differently, so a winner measured over one
    /// cache does not serve another. A packed cache's are stated as the query's, and
    /// [`packed`](Self::packed) says what its keys and values are stored in.
    pub elements: AttentionKeyElements,
    /// Query heads.
    pub head_count: usize,
    /// Key/value heads (GQA when fewer than `head_count`).
    pub kv_head_count: usize,
    /// Elements a query and a key are scored over.
    pub head_dim_count: usize,
    /// Elements of a value and of an output row.
    pub value_dim_count: usize,
    /// Query positions of a sequence, or its longest run where the queries lie end to end, at
    /// their bucket ([`positions_bucket`](Self::positions_bucket)).
    pub query_count: usize,
    /// Key positions: the depth the call attends, as its caller states it, at its bucket
    /// ([`positions_bucket`](Self::positions_bucket)).
    pub key_count: usize,
    #[autotune(anchor(exp(min = 1, max = 64, base = 2)))]
    pub batch_count: usize,
    /// Which keys a query sees: a causal mask and a window are part of the computation, not a
    /// detail of it.
    pub visibility: AttentionVisibility,
    /// Which scale the scores take.
    pub scale: ScoreScale,
    /// Positions a page holds where the keys and values are read through a page table: a paged
    /// read costs what a dense one does not, so a winner measured on one does not serve the other.
    pub page_size: Option<usize>,
    /// Whether a mask tensor narrows the keys each query sees: its read is a cost per score
    /// the unmasked launch does not pay.
    pub masked: bool,
    /// Whether a distance bias weighs the seen scores: it is read a cell a score and leaves no
    /// step unmasked, so a winner measured without one does not serve it.
    pub biased: bool,
    /// How the queries lie, their total at its bucket where they lie end to end: the routines
    /// that merge split keys outside the tiles decline queries end to end, so a winner measured
    /// on one does not serve the other.
    pub query_layout: QueryLayout,
    /// Whether the caller attaches a workspace: the routines keeping partials, counters or a
    /// converted query there decline a launch without one.
    pub has_workspace: bool,
    /// How the keys and values are packed, where they are: fewer kernels read a packed cache, and
    /// each decodes its widths and its fix-up at a cost of its own.
    ///
    /// Left out of a stored key where there is none: a tune is looked up by the bytes of its key,
    /// and a float cache's say nothing of packing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub packed: Option<PackedLayout>,
}

impl AttentionKey {
    /// The key of `problem` scored as `scoring` says, masked where `masked` holds, over the first
    /// `depth_count` keys: its queries, its depth and the total of queries end to end at their
    /// buckets. `scoring` is the caller's: the problem's visibility is the one its query dimension
    /// reads.
    pub fn at_depth(
        problem: &AttentionRoutineProblem,
        scoring: AttentionScoring,
        masked: bool,
        depth_count: usize,
    ) -> Self {
        let (_, heads, queries) = problem.caller_dims();
        let query_layout = match problem.queries {
            QueryLayout::EndToEnd { total_count } => QueryLayout::EndToEnd {
                total_count: Self::positions_bucket(total_count),
            },
            dense @ QueryLayout::Dense { .. } => dense,
        };
        let elements = &problem.elements;
        Self::new(
            AttentionKeyElements {
                query: elements.lhs,
                key: elements.rhs0,
                value: elements.rhs1,
            },
            heads,
            problem.kv_head_count,
            problem.head_dim_count,
            problem.value_dim_count,
            Self::positions_bucket(queries),
            Self::positions_bucket(depth_count),
            problem.batch_count,
            scoring.visibility,
            scoring.scale,
            problem.cache.page_size(),
            masked,
            false,
            query_layout,
            problem.workspace.is_some(),
            problem.cache.packed(),
        )
    }

    /// The extent a key holds for a call of `positions` query or key positions: the power of two
    /// at or above them, and none for none, so a call of no position is keyed apart from one.
    pub fn positions_bucket(positions: usize) -> usize {
        match positions {
            0 => 0,
            positions => positions.next_power_of_two(),
        }
    }

    /// Query heads per key head, where some heads split evenly over them.
    pub fn group(&self) -> Option<usize> {
        (self.kv_head_count > 0
            && self.head_count > 0
            && self.head_count.is_multiple_of(self.kv_head_count))
        .then(|| self.head_count / self.kv_head_count)
    }
}

/// The problem a tuning **key** describes, at its bucket's extents ([`AttentionKey`]): operands of
/// the key's elements, the output at the query's, dense rows of the head and value dims starting
/// where their buffers do, packed where the key says how, read through a page table where the key
/// has a page size, and a workspace of every byte where the key has one.
impl TryFrom<&AttentionKey> for AttentionRoutineProblem {
    type Error = Decline;

    /// # Errors
    ///
    /// [`ATTENTION_GROUP_UNEVEN`], where the key's query heads do not split evenly over its key
    /// heads.
    fn try_from(key: &AttentionKey) -> Result<Self, Decline> {
        let group = key.group().ok_or(ATTENTION_GROUP_UNEVEN)?;
        let elements = key.elements;
        let rows = |innermost: usize| ElemAlignment::new(&[1, innermost], &[innermost, 1]);
        let (group, queries, visibility) =
            key.query_layout
                .dimension()
                .read(group, key.query_count, key.visibility);
        let distinct_query_count = match key.query_layout {
            QueryLayout::EndToEnd { total_count } => key.head_count * total_count,
            QueryLayout::Dense { .. } => key.batch_count * key.head_count * key.query_count,
        } * key.head_dim_count;
        Ok(Self {
            batch_count: key.batch_count,
            kv_head_count: key.kv_head_count,
            group_count: group,
            query_count: queries,
            key_count: key.key_count,
            head_dim_count: key.head_dim_count,
            value_dim_count: key.value_dim_count,
            visibility,
            elements: DualContractOperands {
                lhs: elements.query,
                rhs0: elements.key,
                rhs1: elements.value,
                out: elements.query,
            },
            elem_alignments: DualContractOperands {
                lhs: rows(key.head_dim_count),
                rhs0: rows(key.head_dim_count),
                rhs1: rows(key.value_dim_count),
                out: rows(key.value_dim_count),
            },
            // A key describes operands a launch views whole.
            start_bytes: DualContractOperands {
                lhs: 0,
                rhs0: 0,
                rhs1: 0,
                out: 0,
            },
            cache: match (key.packed, key.page_size) {
                (Some(layout), page_size) => AttentionCacheLayout::Packed { layout, page_size },
                (None, Some(page_size)) => AttentionCacheLayout::Pages { page_size },
                (None, None) => AttentionCacheLayout::Sequences,
            },
            queries: key.query_layout,
            distinct_query_count,
            workspace: key
                .has_workspace
                .then_some(AttentionWorkspaceBytes::UNBOUNDED),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::test_support::packed_layout;
    use crate::kernels::{KeyFixup, QueryDimension, QueryPlacement};
    use cubecl::ir::FloatKind;

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    /// Query heads, key heads and head dim: a GQA group of four.
    const HEADS: (usize, usize, usize) = (8, 2, 64);

    /// The scoring of `queries` positions of one sequence: causal past one.
    fn scoring(queries: usize) -> AttentionScoring {
        let visibility = AttentionVisibility::new(queries > 1, None, QueryPlacement::Last);
        AttentionScoring::standard(visibility)
    }

    /// The problem the tensors of `queries` positions of one sequence state over a cache of
    /// `positions` keys laid in one buffer, or in pages of `page_size`.
    fn problem(
        queries: usize,
        positions: usize,
        page_size: Option<usize>,
    ) -> AttentionRoutineProblem {
        let (heads, kv_heads, head_dim) = HEADS;
        let visibility = scoring(queries).visibility;
        let dimension = QueryDimension::new(queries, visibility);
        let (group, seq_q, visibility) = dimension.read(heads / kv_heads, queries, visibility);
        AttentionRoutineProblem {
            group_count: group,
            query_count: seq_q,
            visibility,
            cache: page_size.map_or(AttentionCacheLayout::Sequences, |page_size| {
                AttentionCacheLayout::Pages { page_size }
            }),
            queries: QueryLayout::Dense { dimension },
            ..AttentionRoutineProblem::dense(
                (1, heads, kv_heads),
                (queries, positions),
                (head_dim, head_dim),
                F16,
            )
        }
    }

    /// The key of `queries` positions attending `depth` keys of a cache of `positions`.
    fn key(
        queries: usize,
        depth: usize,
        positions: usize,
        page_size: Option<usize>,
    ) -> AttentionKey {
        let problem = problem(queries, positions, page_size);
        AttentionKey::at_depth(&problem, scoring(queries), false, depth)
    }

    /// A power of two is its own bucket, so a chunk of 512 queries is keyed at 512, and any
    /// extent past it at the next; no position is a bucket of its own.
    #[test]
    fn a_bucket_is_the_power_of_two_at_or_above() {
        let buckets = [0, 1, 300, 512, 513, 2048, 2049].map(AttentionKey::positions_bucket);
        assert_eq!(buckets, [0, 1, 512, 512, 1024, 2048, 4096]);
    }

    /// **A key holds the depth its call attends.** A chunk of 512 queries and a decode step,
    /// each at 512 keys and at 32768, over one cache, are keyed apart, at their depths, every
    /// head of the group a head of the key.
    #[test]
    fn a_call_is_keyed_at_its_depth() {
        for queries in [1, 512] {
            let shallow = key(queries, 512, 65536, None);
            let deep = key(queries, 32768, 65536, None);
            assert_eq!((shallow.query_count, shallow.key_count), (queries, 512));
            assert_eq!((deep.query_count, deep.key_count), (queries, 32768));
            assert_eq!((shallow.head_count, shallow.group()), (HEADS.0, Some(4)));
            assert_ne!(shallow, deep, "{queries} queries");
        }
    }

    /// **Every call of one bucket is the same call to autotune.** Depths from just past one power
    /// of two to the next share one key, so one winner; the next power's first depth does not.
    #[test]
    fn a_bucket_is_one_key() {
        for queries in [1, 37, 512] {
            let first = key(queries, 1025, 4096, None);
            for depth in [1500, 2048] {
                assert_eq!(key(queries, depth, 4096, None), first, "{queries} queries");
            }
            assert_ne!(key(queries, 2049, 4096, None), first, "{queries} queries");
        }
    }

    /// **No key reads a cache's capacity.** One depth over caches from as deep as the call to
    /// far deeper tunes under one key; over pages, under one key that differs only by the page
    /// size, a layout and not a size.
    #[test]
    fn a_cache_of_any_capacity_is_keyed_alike() {
        for queries in [1, 37, 512] {
            let depth = 1024;
            let shortest = key(queries, depth, depth, None);
            assert_eq!(key(queries, depth, 65536, None), shortest);
            let paged = key(queries, depth, 4096, Some(16));
            assert_eq!(paged.page_size, Some(16));
            assert_eq!(key(queries, depth, 65536, Some(16)), paged);
        }
    }

    /// **Each side of a cache is keyed at its own element.** A chunk and a decode step over `f16`
    /// keys and values, over `e4m3` keys beside `f16` values, and over both `e4m3`, tune under
    /// three keys: a winner over one reads the others' operands differently or not at all.
    #[test]
    fn each_side_of_a_cache_is_keyed_at_its_own_element() {
        let e4m3 = ElemType::Float(FloatKind::E4M3);
        for queries in [1, 512] {
            let keyed = [(F16, F16), (e4m3, F16), (e4m3, e4m3)].map(|(key, value)| {
                let mut problem = problem(queries, 4096, None);
                problem.elements.rhs0 = key;
                problem.elements.rhs1 = value;
                AttentionKey::at_depth(&problem, scoring(queries), false, 1024)
            });
            for (index, key) in keyed.iter().enumerate() {
                for other in &keyed[index + 1..] {
                    assert_ne!(key, other, "{queries} queries");
                }
            }
        }
    }

    /// [`problem`] of `queries` over a cache packed as `layout` says, laid in one buffer or in
    /// pages of `page_size`: under the fix-up, the query is twice as wide as a packed row.
    fn packed_problem(
        queries: usize,
        layout: PackedLayout,
        page_size: Option<usize>,
    ) -> AttentionRoutineProblem {
        let dense = problem(queries, 4096, None);
        AttentionRoutineProblem {
            head_dim_count: dense.value_dim_count * (1 + layout.fixup.bits() as usize),
            cache: AttentionCacheLayout::Packed { layout, page_size },
            ..dense
        }
    }

    /// **Each packed layout is keyed apart.** The widths of the keys and of the values, the keys'
    /// fix-up and the pages each change what a kernel reads and decodes, so no two of them, nor a
    /// float cache, share a winner.
    #[test]
    fn each_packed_layout_is_keyed_apart() {
        let layouts = [(4, 4), (8, 8), (4, 8), (8, 4)].map(|(key_bits, value_bits)| {
            [KeyFixup::RoundOnly, KeyFixup::Qjl]
                .map(|fixup| packed_layout(key_bits, value_bits, fixup))
        });
        for queries in [1, 512] {
            let key_of = |problem| AttentionKey::at_depth(&problem, scoring(queries), false, 1024);
            let packed = layouts.as_flattened().iter().flat_map(|&layout| {
                [None, Some(16), Some(64)]
                    .map(|page_size| key_of(packed_problem(queries, layout, page_size)))
            });
            let float = [None, Some(16)].map(|page_size| key(queries, 1024, 4096, page_size));

            let keys: Vec<_> = packed.chain(float).collect();
            let apart: std::collections::HashSet<_> = keys.iter().collect();

            assert_eq!(apart.len(), keys.len(), "{queries} queries");
        }
    }

    /// The names of `key`'s fields as a tune stores it.
    fn stored_fields(key: &AttentionKey) -> Vec<String> {
        let mut bytes = Vec::new();
        ciborium::into_writer(key, &mut bytes).expect("a key serializes");
        let stored: ciborium::Value = ciborium::from_reader(&bytes[..]).expect("a key reads back");
        let read: AttentionKey = ciborium::from_reader(&bytes[..]).expect("a key reads back");
        assert_eq!(&read, key);
        stored
            .into_map()
            .expect("a key is a map of its fields")
            .into_iter()
            .map(|(name, _)| name.into_text().expect("a field is named"))
            .collect()
    }

    /// **A float call is stored without a packed layout.** A tune is looked up by the bytes of its
    /// key, so a float key holds these fields, in this order, and no other.
    #[test]
    fn a_float_key_is_stored_without_a_packed_layout() {
        const FLOAT_FIELDS: [&str; 15] = [
            "elements",
            "head_count",
            "kv_head_count",
            "head_dim_count",
            "value_dim_count",
            "query_count",
            "key_count",
            "batch_count",
            "visibility",
            "scale",
            "page_size",
            "masked",
            "biased",
            "query_layout",
            "has_workspace",
        ];
        let layout = packed_layout(4, 4, KeyFixup::Qjl);
        let packed = packed_problem(1, layout, Some(16));

        let float = stored_fields(&key(1, 1024, 4096, Some(16)));
        let packed = stored_fields(&AttentionKey::at_depth(&packed, scoring(1), false, 1024));

        assert_eq!(float, FLOAT_FIELDS);
        assert_eq!(packed, [&FLOAT_FIELDS[..], &["packed"]].concat());
    }

    /// A key states the problem it was keyed from, at its buckets, so keying that problem again
    /// gives the same key: at a single query, at several, end to end, at a value dim other than
    /// the head dim, with a workspace attached, and over a packed cache in one buffer or in pages.
    #[test]
    fn a_key_is_its_own_key() {
        let end_to_end = AttentionRoutineProblem {
            queries: QueryLayout::EndToEnd { total_count: 300 },
            ..problem(37, 4096, None)
        };
        let wide_values = AttentionRoutineProblem {
            value_dim_count: 96,
            ..problem(1, 4096, Some(16))
        };
        let with_workspace = AttentionRoutineProblem {
            workspace: Some(AttentionWorkspaceBytes::ZERO),
            ..problem(512, 4096, None)
        };
        let problems = [
            problem(1, 4096, None),
            end_to_end,
            wide_values,
            with_workspace,
            packed_problem(1, packed_layout(4, 8, KeyFixup::Qjl), Some(16)),
            packed_problem(512, packed_layout(8, 4, KeyFixup::RoundOnly), None),
        ];
        for problem in problems {
            let queries = problem
                .queries
                .dimension()
                .caller_extents(problem.group_count, problem.query_count)
                .1;
            let key = AttentionKey::at_depth(&problem, scoring(queries), true, 1500);
            let stated = AttentionRoutineProblem::try_from(&key).expect("an even group");
            assert_eq!(
                AttentionKey::at_depth(&stated, scoring(queries), true, key.key_count),
                key
            );
            assert_eq!(stated.value_dim_count, problem.value_dim_count);
        }
    }

    /// Query heads that do not split evenly over the key heads, or no query head, state no
    /// problem.
    #[test]
    fn an_uneven_or_empty_group_states_no_problem() {
        for (heads, kv_heads) in [(6, 4), (0, 2), (4, 0)] {
            let key = AttentionKey {
                head_count: heads,
                kv_head_count: kv_heads,
                ..key(1, 2048, 2048, None)
            };
            assert_eq!(
                AttentionRoutineProblem::try_from(&key).err(),
                Some(ATTENTION_GROUP_UNEVEN)
            );
        }
    }

    /// **Both contractions, and nothing between them.** A roofline that counted one would be
    /// half the ceiling every candidate is measured against.
    #[test]
    fn a_decode_costs_two_contractions() {
        let (heads, _, head_dim) = HEADS;
        let work = problem(1, 4096, None).one_query_work_at_depth(256);
        let one_contraction = 2 * heads * 256 * head_dim;
        assert_eq!(work.compute_ops, 2 * one_contraction);
    }

    /// A decode over a cache is priced at its depth, not at the cache, the query, the keys, the
    /// values and the output each once.
    #[test]
    fn a_decode_is_priced_at_its_depth() {
        let (heads, kv_heads, head_dim) = HEADS;
        let small = problem(1, 2048, None).one_query_work_at_depth(2048);
        let large = problem(1, 65536, None).one_query_work_at_depth(2048);
        assert_eq!(small.bytes, large.bytes);
        let kv_bytes = 2 * kv_heads * 2048 * head_dim * F16.size();
        let query_and_out_bytes = 2 * heads * head_dim * F16.size();
        assert_eq!(small.bytes, kv_bytes + query_and_out_bytes);
    }

    /// A decode over a packed cache is priced at the bytes its rows are stored in, their codes, a
    /// norm each and the keys' residual length under the fix-up, whatever its lines decode to.
    #[test]
    fn a_packed_decode_is_priced_at_its_stored_bytes() {
        let (heads, kv_heads, coords) = HEADS;
        const NORM: usize = size_of::<f32>();
        for (fixup, residual) in [(KeyFixup::RoundOnly, 0), (KeyFixup::Qjl, size_of::<f32>())] {
            let problem = packed_problem(1, packed_layout(4, 8, fixup), Some(16));

            let work = problem.one_query_work_at_depth(2048);

            let key_row = coords / 2 + NORM + residual;
            let value_row = coords + NORM;
            let query_and_out = heads * (problem.head_dim_count + coords) * F16.size();
            assert_eq!(
                work.bytes,
                kv_heads * 2048 * (key_row + value_row) + query_and_out,
                "{fixup:?}"
            );
        }
    }

    /// **A decode is priced at no more than its buffers hold.** A depth its caller rounded up to
    /// 512 is priced at the 300 positions one buffer holds, or the 320 its pages hold.
    #[test]
    fn a_decode_is_priced_within_its_buffers() {
        assert_eq!(
            problem(1, 300, None).one_query_work_at_depth(512),
            problem(1, 300, None).one_query_work_at_depth(300)
        );
        assert_eq!(
            problem(1, 320, Some(16)).one_query_work_at_depth(512),
            problem(1, 320, Some(16)).one_query_work_at_depth(320)
        );
    }
}
