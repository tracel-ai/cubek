//! The problem a routine computes, and the dimension its queries are read along.

use crate::kernels::{
    AttentionVisibility, AttentionWorkspaceBytes, KeyFixup, PackedLayout, QueryPlacement,
};
use cubecl::features::TypeUsage;
use cubecl::ir::{ElemType, FloatKind, UIntKind};
use cubecl::tile::launch::Decline;
use cubecl::tile::layout::ElemAlignment;
use cubecl::tile::{Dimension, Semiring, Space};
use cubecl::tune::Work;
use cubecl::zspace::metadata::Metadata;
use cubek_compose::problem::MapOp;
use cubek_compose::settings::{
    B, D, DV, DualContractCacheKind, DualContractOperand, DualContractOperands,
    DualContractReading, DualContractWorkItem, G, KV, Q, S,
};
use cubek_compose::{
    Composable, CompositionRecorder, DUAL_CONTRACT_EXTENT_EMPTY, DUAL_CONTRACT_PACKED_UNREAD,
    DUAL_CONTRACT_WORD_ALIGNMENT_UNMET,
};
use cubek_std::Hardware;
use cubek_std::algebra::Algebra;
use cubek_std::operand::{CodebookSpec, OperandBindingSpec, ProjectionKind, TensorId};
use cubek_std::routine::EstimatedProblem;
use cubek_std::tensor::{ELEMENT_NOT_ON_DEVICE, Placement, PlainTensor};
use serde::{Deserialize, Serialize};

/// What every attention schedule declines of an empty problem: no sequence, head, query or
/// feature, whose output holds nothing to write.
pub const ATTENTION_EXTENT_EMPTY: Decline = DUAL_CONTRACT_EXTENT_EMPTY;

/// What an attention schedule declines when a float operand decoded from `u32` words settles on a
/// vector width that does not cover a whole number of 32-bit words (for example due to unaligned
/// strides, start offset, or a narrow device vector limit).
pub const ATTENTION_WORD_ALIGNMENT_UNMET: Decline = DUAL_CONTRACT_WORD_ALIGNMENT_UNMET;

/// `out[b, q, h] = softmax(query[b, h, q] · key[b, h / g]ᵀ · scale) · value[b, h / g]`, `g` the
/// `group_count`, as the host describes it, its queries along the dimension [`QueryDimension`]
/// says: a single position's `group_count` heads are `group_count` queries of one head.
///
/// The queries are the last `query_count` positions of the attended keys, whose count `len` only
/// the device holds: `key_count` is the capacity the key and value buffers are allocated to, of
/// which the kernel reads the first `len`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttentionRoutineProblem {
    pub batch_count: usize,
    pub kv_head_count: usize,
    /// Query heads per key head.
    pub group_count: usize,
    pub query_count: usize,
    /// The keys the buffers hold, attended or not.
    pub key_count: usize,
    pub head_dim_count: usize,
    pub value_dim_count: usize,
    /// Which of the attended keys a query sees.
    pub visibility: AttentionVisibility,
    /// The element each operand is stored in.
    pub elements: DualContractOperands<ElemType>,
    /// The alignment of each operand's buffer in elements, over the dimensions this kind names.
    pub elem_alignments: DualContractOperands<ElemAlignment>,
    /// Bytes each operand's view starts past its buffer's own start.
    pub start_bytes: DualContractOperands<u64>,
    /// How the keys and values lie.
    pub cache: AttentionCacheLayout,
    /// How the queries lie: `query_count` of every sequence along their dimension, or end to end,
    /// `query_count` then the longest run.
    pub queries: QueryLayout,
    /// The query's elements its buffer holds, each counted once however often its view repeats it
    /// at stride zero: what converting the query writes. Read off its strides at admission; a
    /// key, which holds no strides, states the elements its extents count, never fewer.
    pub distinct_query_count: usize,
    /// The bytes of the caller's workspace where one is attached: what a launch that keeps
    /// partials, counters or a converted query there needs.
    pub workspace: Option<AttentionWorkspaceBytes>,
}

/// How an attention's queries lie.
///
/// Dense queries carry the dimension they are read along: a problem whose group's heads lie along
/// the query dimension does not give back the caller's queries and heads without it.
///
/// # Guarantees
///
/// Queries end to end are read along their positions ([`dimension`](Self::dimension)).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum QueryLayout {
    /// The same count of queries in every sequence, read along `dimension`.
    Dense { dimension: QueryDimension },
    /// Every sequence's queries one after another, `total_count` of them, each sequence's run
    /// placed by its cumulative count.
    EndToEnd { total_count: usize },
}

impl QueryLayout {
    /// The dimension the queries are read along: queries end to end are read along their
    /// positions.
    pub fn dimension(self) -> QueryDimension {
        match self {
            Self::Dense { dimension } => dimension,
            Self::EndToEnd { .. } => QueryDimension::Positions,
        }
    }
}

/// How an attention's keys and values lie.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AttentionCacheLayout {
    /// As sequences, `[b, kv, s, ·]`.
    Sequences,
    /// In two pools of pages of `page_size` positions, each sequence's pages named in order by a
    /// table.
    Pages { page_size: usize },
    /// Packed into words of codebook indices, as `layout` states: as sequences, or in pools of
    /// pages of `page_size` positions a table names.
    Packed {
        layout: PackedLayout,
        page_size: Option<usize>,
    },
}

impl AttentionCacheLayout {
    /// How a microkernel sees the keys and values lie: a packed cache's bit widths and fix-up are
    /// its kernel's to read.
    pub fn kind(&self) -> DualContractCacheKind {
        match *self {
            Self::Sequences => DualContractCacheKind::Sequences,
            Self::Pages { page_size } => DualContractCacheKind::Pages { page_size },
            Self::Packed { .. } => DualContractCacheKind::Packed,
        }
    }

    /// Positions a page holds, where the keys and values are read through a page table.
    pub fn page_size(&self) -> Option<usize> {
        match *self {
            Self::Sequences => None,
            Self::Pages { page_size } => Some(page_size),
            Self::Packed { page_size, .. } => page_size,
        }
    }

    /// How the keys and values are packed, where they are.
    pub fn packed(&self) -> Option<PackedLayout> {
        match *self {
            Self::Sequences | Self::Pages { .. } => None,
            Self::Packed { layout, .. } => Some(layout),
        }
    }
}

impl AttentionRoutineProblem {
    /// The element every microkernel of this kind sums in, whatever it reads and writes.
    pub const SUM: ElemType = ElemType::Float(FloatKind::F32);

    /// The widest capacity [`capacity_classes_up_to`](Self::capacity_classes_up_to) lists: a
    /// multiple of [`WIDEST_STEP`](Self::WIDEST_STEP).
    pub const WIDEST_CAPACITY_CLASS: usize = 2048;

    /// A multiple of every step of keys a routine walks, at every setting it lists but the staged
    /// ones six fragments deep along the keys: a cache holding a multiple of it binds its keys as
    /// whole steps, so no other launch over it masks its reads. A capacity off it compiles the
    /// bounded launch, which masks every read of its walk rather than its last step's alone.
    pub const WIDEST_STEP: usize = 256;

    /// The capacities, up to `limit_count` keys, a caller compiling ahead of time runs a prefill
    /// at: every power of two from 2 to [`WIDEST_CAPACITY_CLASS`](Self::WIDEST_CAPACITY_CLASS),
    /// the last one inside `limit_count` standing for it.
    ///
    /// A routine's launch compiles apart where the capacity is not a multiple of its step of keys,
    /// the walk's last step then bounded. Two is a multiple of no step wider than it, and the
    /// widest class of every step [`WIDEST_STEP`](Self::WIDEST_STEP) is a multiple of, so a walk
    /// over the classes compiles both launches of every setting of such a step; the powers between
    /// land the tuning key's buckets ([`AttentionKey`](crate::kernels::AttentionKey)).
    ///
    /// # Guarantees
    ///
    /// The classes increase, none past `limit_count`, and the last is `limit_count` where it is at
    /// most [`WIDEST_CAPACITY_CLASS`](Self::WIDEST_CAPACITY_CLASS).
    pub fn capacity_classes_up_to(limit_count: usize) -> Vec<usize> {
        core::iter::successors(Some(2usize), |&class| {
            (class < limit_count && class < Self::WIDEST_CAPACITY_CLASS).then_some(class * 2)
        })
        .map(|class| class.min(limit_count))
        .collect()
    }

    /// Nothing, where the workspace attached to this problem holds `required`, or where `required`
    /// is nothing: what a routine keeping anything there checks as it prepares.
    ///
    /// # Guarantees
    ///
    /// Admits a `required` of nothing whether a workspace is attached or not.
    ///
    /// # Errors
    ///
    /// [`ATTENTION_WORKSPACE_ABSENT`](crate::ATTENTION_WORKSPACE_ABSENT) where none is attached,
    /// and [`ATTENTION_WORKSPACE_SHORT`](crate::ATTENTION_WORKSPACE_SHORT) where the attached one is
    /// too small.
    pub fn admit_workspace(&self, required: AttentionWorkspaceBytes) -> Result<(), Decline> {
        required.held_by(self.workspace)
    }

    /// [`admit_workspace`](Self::admit_workspace), also verifying every required buffer fits
    /// within `hw`'s largest single allocation (`max_page_size`).
    ///
    /// # Errors
    ///
    /// As [`admit_workspace`](Self::admit_workspace), and
    /// [`ATTENTION_WORKSPACE_PAST_DEVICE`](crate::ATTENTION_WORKSPACE_PAST_DEVICE) where any
    /// required buffer exceeds `hw`'s `max_page_size`.
    pub fn admit_workspace_on(
        &self,
        hw: &Hardware,
        required: AttentionWorkspaceBytes,
    ) -> Result<(), Decline> {
        self.admit_workspace(required)?;
        required.fits_allocation_limit(hw.properties.memory.max_page_size)
    }

    /// Nothing, where `hw` runs every element of this problem: it computes in and stores the
    /// query's, and stores each side of the cache's. What every routine checks as it prepares.
    ///
    /// # Guarantees
    ///
    /// Reads only the Features `hw` reports, never a client.
    ///
    /// # Errors
    ///
    /// [`ELEMENT_NOT_ON_DEVICE`].
    pub fn admit_on(&self, hw: &Hardware) -> Result<(), Decline> {
        let usage = |element| hw.properties.features.type_usage(element);
        let computed =
            usage(self.elements.lhs).is_superset(TypeUsage::Arithmetic | TypeUsage::Buffer);
        let stored = [self.elements.rhs0, self.elements.rhs1, self.elements.out]
            .into_iter()
            .all(|side| usage(side).contains(TypeUsage::Buffer));
        match computed && stored {
            true => Ok(()),
            false => Err(ELEMENT_NOT_ON_DEVICE),
        }
    }

    /// Nothing, where this problem has a sequence, a head, a query (among all the sequences', where
    /// they lie end to end) and a feature: what every routine checks as it prepares, an empty
    /// output being no launch.
    ///
    /// # Guarantees
    ///
    /// The keys the buffers hold are not among the extents it checks: an empty cache is each
    /// routine's to serve.
    ///
    /// # Errors
    ///
    /// [`ATTENTION_EXTENT_EMPTY`].
    pub fn admit_extents(&self) -> Result<(), Decline> {
        let queries = match self.queries {
            QueryLayout::EndToEnd { total_count } => total_count,
            QueryLayout::Dense { .. } => self.query_count,
        };
        let extents = [
            self.batch_count,
            self.kv_head_count,
            self.group_count,
            self.query_count,
            queries,
            self.head_dim_count,
            self.value_dim_count,
        ];
        match extents.contains(&0) {
            true => Err(ATTENTION_EXTENT_EMPTY),
            false => Ok(()),
        }
    }

    /// This problem on a workspace of any size: what the bytes a launch keeps are counted on.
    ///
    /// # Guarantees
    ///
    /// Differs from this problem in its workspace alone.
    pub fn unbounded(&self) -> Self {
        Self {
            workspace: Some(AttentionWorkspaceBytes::UNBOUNDED),
            ..self.clone()
        }
    }

    /// What every microkernel of this problem is handed.
    pub fn work_item(&self) -> DualContractWorkItem {
        DualContractWorkItem {
            elements: self.elements,
            sum: Self::SUM,
            reading: DualContractReading::Rounded,
            cache: self.cache.kind(),
            group: self.group_count,
            head_dim: self.head_dim_count,
            val_dim: self.value_dim_count,
        }
    }

    /// Query heads.
    pub fn heads(&self) -> usize {
        self.kv_head_count * self.group_count
    }

    /// Every dimension of the problem at its extent: what a routine partitions.
    pub fn space(&self) -> Space {
        Space::new(&[
            (B, self.batch_count),
            (KV, self.kv_head_count),
            (G, self.group_count),
            (Q, self.query_count),
            (S, self.key_count),
            (D, self.head_dim_count),
            (DV, self.value_dim_count),
        ])
    }

    /// Elements `operand` holds.
    pub fn elements_of(&self, operand: DualContractOperand) -> usize {
        let (queries, keys) = (
            self.batch_count * self.heads() * self.query_count,
            self.batch_count * self.kv_head_count * self.key_count,
        );
        match operand {
            DualContractOperand::Lhs => queries * self.head_dim_count,
            DualContractOperand::Rhs0 => keys * self.head_dim_count,
            DualContractOperand::Rhs1 => keys * self.value_dim_count,
            DualContractOperand::Out => queries * self.value_dim_count,
        }
    }

    /// What one query of each head costs over the first `depth_count` keys, or every key the
    /// buffers hold where fewer: both contractions, and every operand's stored bytes read or
    /// written once, a packed cache's its codes' and its norms'.
    ///
    /// # Guarantees
    ///
    /// Counts one query of every head of every sequence however the queries lie
    /// ([`caller_dims`](Self::caller_dims)).
    pub fn one_query_work_at_depth(&self, depth_count: usize) -> Work {
        let (batch, heads, _) = self.caller_dims();
        let depth = depth_count.min(self.key_count);
        let (queries, keys) = (batch * heads, batch * self.kv_head_count * depth);
        Work {
            // **Two** contractions over the same scores, `q · kᵀ` and `p · v`, each one
            // multiply-accumulate, two operations, per key and dim: one query sits at the end of
            // the attended keys, so every key it scores is one it attends.
            compute_ops: 2 * queries * depth * (self.head_dim_count + self.value_dim_count),
            bytes: queries * self.row_bytes(DualContractOperand::Lhs)
                + keys * self.row_bytes(DualContractOperand::Rhs0)
                + keys * self.row_bytes(DualContractOperand::Rhs1)
                + queries * self.row_bytes(DualContractOperand::Out),
        }
    }

    /// The batch, the query heads and the queries of a sequence as the caller states them: a group's
    /// heads read along the queries are heads of one position.
    ///
    /// # Guarantees
    ///
    /// Their product is the problem's sequences times its key heads, group and queries.
    pub fn caller_dims(&self) -> (usize, usize, usize) {
        let (group, queries) = self
            .queries
            .dimension()
            .caller_extents(self.group_count, self.query_count);
        (self.batch_count, self.kv_head_count * group, queries)
    }
}

impl AttentionRoutineProblem {
    /// Bytes one row of `operand` is stored in. A packed row holds a value dim of codes whichever
    /// side it is on: a query widened for the keys' fix-up reads the same codes twice.
    fn row_bytes(&self, operand: DualContractOperand) -> usize {
        let element = self.elements.get(operand).size();
        match (operand, self.cache.packed()) {
            (DualContractOperand::Rhs0, Some(layout)) => layout.key_row_bytes(self.value_dim_count),
            (DualContractOperand::Rhs1, Some(layout)) => {
                layout.value_row_bytes(self.value_dim_count)
            }
            (DualContractOperand::Lhs | DualContractOperand::Rhs0, _) => {
                self.head_dim_count * element
            }
            (DualContractOperand::Rhs1 | DualContractOperand::Out, _) => {
                self.value_dim_count * element
            }
        }
    }
}

impl Composable for AttentionRoutineProblem {
    fn describe(&self, recorder: &mut CompositionRecorder) {
        recorder.dims(&[
            (B, self.batch_count),
            (KV, self.kv_head_count),
            (G, self.group_count),
            (Q, self.query_count),
            (S, self.key_count),
            (D, self.head_dim_count),
            (DV, self.value_dim_count),
        ]);
        let query = recorder.input(&[B, KV, G, Q, D]);
        let key = recorder.input(&[B, KV, S, D]);
        let value = recorder.input(&[B, KV, S, DV]);

        let query_ends = match self.queries {
            QueryLayout::EndToEnd { total_count } => {
                let ends = recorder.input(&[B]);
                recorder.set_projection(
                    query,
                    ProjectionKind::RunDelimited {
                        ends_input: ends,
                        run_dim: Q,
                        total_extent_count: Some(total_count),
                    },
                );
                Some(ends)
            }
            QueryLayout::Dense { .. } => None,
        };

        let scale = recorder.scalar();
        let raw_scores = recorder.contract(query, key, Semiring::SumProd, &[D]);
        let scaled = recorder.map(MapOp::Mul, &[raw_scores, scale]);
        let softmax_in = recorder.map(
            MapOp::BandMask {
                visibility: self.visibility,
                has_external_mask: false,
                has_lengths: true,
            },
            &[scaled],
        );
        let probs = recorder.reduce_into(
            softmax_in,
            Algebra::OnlineSoftmax,
            &[S],
            &[B, KV, G, Q, S],
            None,
        );
        let out = recorder.contract(probs, value, Semiring::SumProd, &[S]);
        recorder.output(out).dynamic(&[B, Q, S]);

        let binding = |id: TensorId, op: DualContractOperand, inner_dim: Dimension| {
            OperandBindingSpec::plain(id, self.elements.get(op))
                .with_inner_dim(inner_dim)
                .with_rounded_tf32(op != DualContractOperand::Out)
                .with_placement(Placement {
                    elem_alignment: self.elem_alignments.get(op),
                    start_bytes: self.start_bytes.get(op),
                })
        };
        let q_binding = binding(query, DualContractOperand::Lhs, D);
        let k_base = binding(key, DualContractOperand::Rhs0, D);
        let v_base = binding(value, DualContractOperand::Rhs1, DV);
        let out_binding = binding(out, DualContractOperand::Out, DV);
        let (k_binding, v_binding, table) = match self.cache {
            AttentionCacheLayout::Sequences => (k_base, v_base, None),
            AttentionCacheLayout::Pages { page_size } => {
                let table = recorder.input(&[B, S]);
                let projection = ProjectionKind::Paged {
                    page_table_input: table,
                    page_size_count: page_size.min(u32::MAX as usize) as u32,
                };
                recorder
                    .set_projection(key, projection.clone())
                    .set_projection(value, projection);
                (k_base, v_base, Some(table))
            }
            AttentionCacheLayout::Packed { layout, .. } => {
                let (k_packed, v_packed) = packed_cache_bindings(layout, k_base, v_base);
                (k_packed, v_packed, None)
            }
        };

        recorder
            .bind(q_binding)
            .bind(k_binding)
            .bind(v_binding)
            .bind(out_binding);
        let u32_elem = ElemType::UInt(UIntKind::U32);
        for id in [table, query_ends].into_iter().flatten() {
            recorder.bind_plain(id, u32_elem);
        }
    }
}

/// Pure helper problem describing the strided float cast converting a query into workspace
/// memory before an attention launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AttentionQueryCastProblem {
    /// Number of distinct elements held in the query buffer.
    pub element_count: usize,
    /// Stored query element type.
    pub src_elem: ElemType,
    /// Target element type served by the attention microkernel.
    pub dst_elem: ElemType,
}

impl AttentionQueryCastProblem {
    /// Builds a query-cast problem for `problem`'s distinct query elements into `dst_elem`.
    pub const fn for_query(problem: &AttentionRoutineProblem, dst_elem: ElemType) -> Self {
        Self {
            element_count: problem.distinct_query_count,
            src_elem: problem.elements.lhs,
            dst_elem,
        }
    }

    /// Workspace bytes required to store the converted query.
    pub fn workspace_bytes(&self) -> AttentionWorkspaceBytes {
        AttentionWorkspaceBytes {
            query_bytes: (self.element_count * self.dst_elem.size()) as u64,
            ..AttentionWorkspaceBytes::ZERO
        }
    }
}

impl Composable for AttentionQueryCastProblem {
    fn describe(&self, recorder: &mut CompositionRecorder) {
        const ELEM: Dimension = Dimension(0);
        recorder.dims(&[(ELEM, self.element_count)]);
        let src = recorder.input(&[ELEM]);
        let dst = recorder.map(MapOp::Cast, &[src]);
        recorder
            .output(dst)
            .dynamic(&[ELEM])
            .bind_plain(src, self.src_elem)
            .bind_plain(dst, self.dst_elem);
    }
}

/// Pure helper problem describing the `u32` page-index composition translating listed key blocks
/// through a per-sequence page table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AttentionPageComposeProblem {
    /// Number of sequences (`blocks.shape(0)`).
    pub sequences_count: usize,
    /// Number of listed blocks per sequence (`blocks.shape(1)`).
    pub listed_count: usize,
    /// Number of logical blocks per cache page.
    pub blocks_per_page_count: usize,
}

impl AttentionPageComposeProblem {
    /// Total composed table entries.
    pub const fn entry_count(&self) -> usize {
        self.sequences_count.saturating_mul(self.listed_count)
    }
}

impl Composable for AttentionPageComposeProblem {
    fn describe(&self, recorder: &mut CompositionRecorder) {
        const SEQ: Dimension = Dimension(0);
        const SLOT: Dimension = Dimension(1);
        const PAGE: Dimension = Dimension(2);
        let u32_elem = ElemType::UInt(UIntKind::U32);
        recorder.dims(&[
            (SEQ, self.sequences_count),
            (SLOT, self.listed_count),
            (PAGE, 1),
        ]);
        let blocks = recorder.input(&[SEQ, SLOT]);
        let pages = recorder.input(&[SEQ, PAGE]);
        let out = recorder.map_into(
            MapOp::ComposePageIndex {
                block_size_count: self.blocks_per_page_count,
            },
            &[blocks, pages],
            &[SEQ, SLOT],
        );
        recorder
            .output(out)
            .dynamic(&[SEQ, SLOT])
            .bind_plain(blocks, u32_elem)
            .bind_plain(pages, u32_elem)
            .bind_plain(out, u32_elem);
    }
}

/// Pure helper problem describing the plane-scope online-softmax merge over split partial slots.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AttentionSplitMergeProblem {
    /// Number of sequences (`B`).
    pub batch_count: usize,
    /// Number of key/value heads (`KV`).
    pub kv_head_count: usize,
    /// Query heads per key/value head (`G`).
    pub group_count: usize,
    /// Query positions per sequence (`Q`).
    pub query_count: usize,
    /// Number of split slots merged per query.
    pub split_count: usize,
    /// Output feature dimension (`DV`).
    pub value_dim_count: usize,
    /// Accumulator / partial-slot element type.
    pub sum_elem: ElemType,
    /// Final output element type.
    pub out_elem: ElemType,
    /// Preferred vector width for partial-slot reads, in scalars.
    pub slot_width_scalars: usize,
    /// Element-stride alignment of the destination output buffer.
    pub out_alignment: ElemAlignment,
    /// Byte offset where the destination output view starts past its allocation start.
    pub out_start_bytes: u64,
}

impl AttentionSplitMergeProblem {
    /// Builds the split-merge problem matching a partial hypercube launch of `problem`.
    pub const fn of_partials(
        problem: &AttentionRoutineProblem,
        split_count: usize,
        slot_width_scalars: usize,
    ) -> Self {
        Self {
            batch_count: problem.batch_count,
            kv_head_count: problem.kv_head_count,
            group_count: problem.group_count,
            query_count: problem.query_count,
            split_count,
            value_dim_count: problem.value_dim_count,
            sum_elem: AttentionRoutineProblem::SUM,
            out_elem: problem.elements.out,
            slot_width_scalars,
            out_alignment: problem.elem_alignments.out,
            out_start_bytes: problem.start_bytes.out,
        }
    }
}

impl Composable for AttentionSplitMergeProblem {
    fn describe(&self, recorder: &mut CompositionRecorder) {
        const SPLIT: Dimension = Dimension(9);
        recorder.dims(&[
            (B, self.batch_count),
            (KV, self.kv_head_count),
            (G, self.group_count),
            (Q, self.query_count),
            (SPLIT, self.split_count),
            (DV, self.value_dim_count),
        ]);
        let partials = recorder.input(&[B, KV, G, Q, SPLIT, DV]);
        let out = recorder.reduce_into(
            partials,
            Algebra::OnlineSoftmax,
            &[SPLIT],
            &[B, KV, G, Q, DV],
            None,
        );
        recorder
            .output(out)
            .dynamic(&[B, KV, G, Q])
            .bind_plain(partials, self.sum_elem)
            .bind(
                OperandBindingSpec::plain(out, self.out_elem).with_placement(Placement {
                    elem_alignment: self.out_alignment,
                    start_bytes: self.out_start_bytes,
                }),
            );
    }
}

fn packed_cache_bindings(
    layout: PackedLayout,
    k_binding: OperandBindingSpec,
    v_binding: OperandBindingSpec,
) -> (OperandBindingSpec, OperandBindingSpec) {
    let key_bits = layout.bits.key_bits.min(u8::MAX as u32) as u8;
    let value_bits = layout.bits.value_bits.min(u8::MAX as u32) as u8;
    let has_qjl = layout.fixup == KeyFixup::Qjl;
    (
        k_binding.with_codebook(CodebookSpec {
            value_bits: key_bits,
            codebook_entry_count: 1u32 << layout.bits.key_bits,
            has_qjl_residual: has_qjl,
            qjl_coord_dim: has_qjl.then_some(D),
        }),
        v_binding.with_codebook(CodebookSpec {
            value_bits,
            codebook_entry_count: 1u32 << layout.bits.value_bits,
            has_qjl_residual: false,
            qjl_coord_dim: None,
        }),
    )
}

#[cfg(test)]
impl AttentionRoutineProblem {
    /// A problem of dense operands of `element` throughout, their views starting where their
    /// buffers do: what a routine's pure tests prepare against.
    pub(crate) fn dense(
        (batch, heads, kv_heads): (usize, usize, usize),
        (queries, keys): (usize, usize),
        (head, value): (usize, usize),
        element: ElemType,
    ) -> Self {
        let aligned = |innermost: usize| ElemAlignment::new(&[1, innermost], &[innermost, 1]);
        Self {
            batch_count: batch,
            kv_head_count: kv_heads,
            group_count: heads / kv_heads,
            query_count: queries,
            key_count: keys,
            head_dim_count: head,
            value_dim_count: value,
            visibility: AttentionVisibility::All,
            elements: DualContractOperands {
                lhs: element,
                rhs0: element,
                rhs1: element,
                out: element,
            },
            elem_alignments: DualContractOperands {
                lhs: aligned(head),
                rhs0: aligned(head),
                rhs1: aligned(value),
                // The output's heads are adjacent, so a query head's row starts a row apart.
                out: aligned(value),
            },
            start_bytes: DualContractOperands {
                lhs: 0,
                rhs0: 0,
                rhs1: 0,
                out: 0,
            },
            cache: AttentionCacheLayout::Sequences,
            queries: QueryLayout::Dense {
                dimension: QueryDimension::Positions,
            },
            distinct_query_count: batch * heads * queries * head,
            workspace: None,
        }
    }
}

impl EstimatedProblem for AttentionRoutineProblem {
    /// Two operations per multiply-add of both contractions, every query against every key the
    /// buffers hold, and every operand's elements once. The attended keys are the device's: a
    /// problem is sized to its capacity, and one whose queries see fewer to all of it.
    fn demand(&self) -> Work {
        let pairs = self.batch_count * self.heads() * self.query_count * self.key_count;
        Work {
            compute_ops: 2 * pairs * (self.head_dim_count + self.value_dim_count),
            bytes: DualContractOperand::ALL
                .iter()
                .map(|&operand| self.elements_of(operand) * self.elements.get(operand).size())
                .sum(),
        }
    }
}

/// What a schedule that reads float keys and values declines on a packed cache.
pub const ATTENTION_PACKED_UNREAD: Decline = DUAL_CONTRACT_PACKED_UNREAD;

/// What a problem's query dimension `Q` walks: the query positions of one head, or the heads of one
/// key head's group at a single position.
///
/// A single position of a group of heads is the same attention as each head at that position: it
/// sees every attended key, or the last of them a window spans, and the heads of a group read the
/// same keys. Walked along `Q`, the group fills the part of a fragment one position would leave
/// empty, and its keys are walked once for all of it; the heads are read at their own stride, so
/// nothing is copied.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum QueryDimension {
    /// The query positions of one head, the heads of a group beside them.
    Positions,
    /// A single position's group of heads.
    GroupHeads,
}

impl QueryDimension {
    /// The query dimension of an attention of `queries` positions seeing the keys `visibility`
    /// says. Only a position that is the last attended one reads the group's heads along the query
    /// dimension: a causal query placed first sees the first key alone, which no visibility of a
    /// group's heads states.
    pub fn new(queries: usize, visibility: AttentionVisibility) -> Self {
        match (queries, visibility.anchor()) {
            (1, None | Some(QueryPlacement::Last)) => Self::GroupHeads,
            _ => Self::Positions,
        }
    }

    /// An attention of `group` heads a key head and `queries` positions seeing the keys
    /// `visibility` says, as a problem along this dimension states it: the heads beside each query,
    /// the queries, and which keys a query sees.
    pub fn read(
        self,
        group: usize,
        queries: usize,
        visibility: AttentionVisibility,
    ) -> (usize, usize, AttentionVisibility) {
        match self {
            Self::Positions => (group, queries, visibility),
            Self::GroupHeads => (1, group * queries, visibility.of_last_position()),
        }
    }

    /// The heads a key head and the queries of the attention a problem along this dimension states
    /// as `group` and `queries`: what [`read`](Self::read) took.
    pub fn caller_extents(self, group: usize, queries: usize) -> (usize, usize) {
        match self {
            Self::Positions => (group, queries),
            Self::GroupHeads => (queries, 1),
        }
    }
}

impl QueryDimension {
    /// `tensor`'s heads split into a group per key head over the same buffer, the queries along
    /// this dimension: `[b, kv, g, q, x]`, or where it walks the group's heads `[b, kv, q, g, x]`,
    /// the single position and the heads trading places. `dims` names which of the tensor's four
    /// dims are the batch, the heads, the queries and the last.
    pub(crate) fn view(self, tensor: &PlainTensor, group: usize, dims: [usize; 4]) -> PlainTensor {
        let (shape, strides) = (&tensor.binding().shape, &tensor.binding().strides);
        let [batch, heads, queries, last] = dims;
        let (heads_beside, along_queries) = match self {
            Self::Positions => ((group, strides[heads]), (shape[queries], strides[queries])),
            Self::GroupHeads => ((shape[queries], strides[queries]), (group, strides[heads])),
        };
        let view_shape = vec![
            shape[batch],
            shape[heads] / group,
            heads_beside.0,
            along_queries.0,
            shape[last],
        ];
        let view_strides = vec![
            strides[batch],
            strides[heads] * group,
            heads_beside.1,
            along_queries.1,
            strides[last],
        ];
        tensor.viewed(Metadata::new(view_shape, view_strides))
    }
}

#[cfg(test)]
mod tests {
    use crate::kernels::test_support::{cached, offering, packed_layout, qwen, storing_fp8};
    use crate::kernels::*;
    use cubecl::ir::{ElemType, FloatKind};
    use cubek_std::tensor::ELEMENT_NOT_ON_DEVICE;

    use cubek_compose::settings::S;
    use cubek_microkernel::dual_contract::DualContractRead;
    use cubek_std::Hardware;
    use cubek_std::devices;

    /// An `e4m3` cache is admitted on a device that stores the element, and declined on one that
    /// does not.
    #[test]
    fn an_element_the_device_does_not_store_declines() {
        let e4m3 = ElemType::Float(FloatKind::E4M3);
        let problem = cached(1, 4096, e4m3, e4m3);

        assert_eq!(
            problem.admit_on(&devices::cpu_12()),
            Err(ELEMENT_NOT_ON_DEVICE)
        );
        assert_eq!(problem.admit_on(&storing_fp8(devices::cpu_12())), Ok(()));
    }

    /// A problem of no sequence or no query, a sequence's or all of them end to end, is declined;
    /// one of each is admitted.
    #[test]
    fn an_empty_problem_declines() {
        let one = qwen(1, 1);

        assert_eq!(one.admit_extents(), Ok(()));
        for empty in [
            AttentionRoutineProblem {
                batch_count: 0,
                ..one.clone()
            },
            AttentionRoutineProblem {
                query_count: 0,
                ..one.clone()
            },
            AttentionRoutineProblem {
                queries: QueryLayout::EndToEnd { total_count: 0 },
                ..one.clone()
            },
        ] {
            assert_eq!(empty.admit_extents(), Err(ATTENTION_EXTENT_EMPTY));
        }
    }

    /// Every power of two up to the widest class, the last inside the limit standing for it.
    #[test]
    fn capacity_classes_are_the_powers_of_two_to_the_widest() {
        assert_eq!(
            AttentionRoutineProblem::capacity_classes_up_to(1 << 20),
            vec![2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]
        );
        assert_eq!(
            AttentionRoutineProblem::capacity_classes_up_to(100),
            vec![2, 4, 8, 16, 32, 64, 100]
        );
        assert_eq!(
            AttentionRoutineProblem::capacity_classes_up_to(64),
            vec![2, 4, 8, 16, 32, 64]
        );
    }

    /// The widest step is a multiple of every step of keys a routine walks, at every setting it
    /// lists but [`SIX_FRAGMENTS_DEEP`] on every device the fleet names and on an M2 Pro offering
    /// its square instruction, so a cache of whole widest steps is read unmasked; and the widest
    /// class is a multiple of it, so the classes compile every such setting's launch over whole
    /// steps as well as its bounded one.
    #[test]
    fn every_step_of_keys_divides_the_widest_class() {
        assert!(
            AttentionRoutineProblem::WIDEST_CAPACITY_CLASS
                .is_multiple_of(AttentionRoutineProblem::WIDEST_STEP)
        );
        let fleet = [
            offering(devices::m2_pro(), 8),
            devices::cpu_12(),
            devices::wgpu_no_subgroups(),
            devices::rdna_range(),
            devices::m2_pro(),
            devices::strix_halo(),
            devices::cdna_wave64(),
            devices::h100(),
        ];
        let prepared = [
            fleet
                .iter()
                .map(|hw| assert_steps_divide(hw, AttentionKernel::Unit))
                .sum::<usize>(),
            fleet
                .iter()
                .map(|hw| assert_steps_divide(hw, AttentionKernel::CubeStaged))
                .sum(),
            fleet
                .iter()
                .map(|hw| assert_steps_divide(hw, AttentionKernel::HypercubeLastArrivalShuffle))
                .sum(),
            fleet
                .iter()
                .map(|hw| assert_steps_divide(hw, AttentionKernel::HypercubeShufflePartial))
                .sum(),
        ];
        assert!(
            prepared.iter().all(|&count| count > 0),
            "prepared {prepared:?}"
        );
    }

    /// A problem read from pools of pages offers the same rounded and widened readings as one read
    /// from sequences: `f32` may round to `tf32` and `e4m3` keys/values may widen to the query's
    /// element while keeping the as-stored reading first.
    #[test]
    fn a_paged_problem_offers_rounded_readings() {
        const F32: ElemType = ElemType::Float(FloatKind::F32);
        const BF16: ElemType = ElemType::Float(FloatKind::BF16);
        const E4M3: ElemType = ElemType::Float(FloatKind::E4M3);
        let f32 = AttentionRoutineProblem::dense((1, 32, 8), (1, 4096), (128, 128), F32);
        let paged_f32 = AttentionRoutineProblem {
            cache: AttentionCacheLayout::Pages { page_size: 16 },
            ..f32.clone()
        };
        assert_eq!(
            paged_f32.work_item().readings().collect::<Vec<_>>(),
            f32.work_item().readings().collect::<Vec<_>>()
        );
        assert_eq!(paged_f32.work_item().readings().count(), 2);

        let mut paged_fp8 = AttentionRoutineProblem::dense((1, 32, 8), (512, 4096), (64, 64), BF16);
        paged_fp8.elements.rhs0 = E4M3;
        paged_fp8.elements.rhs1 = E4M3;
        paged_fp8.cache = AttentionCacheLayout::Pages { page_size: 64 };
        let readings: Vec<_> = paged_fp8.work_item().readings().collect();
        assert_eq!(
            readings,
            [
                DualContractRead {
                    score: E4M3,
                    value: E4M3,
                },
                DualContractRead {
                    score: E4M3,
                    value: BF16,
                },
                DualContractRead {
                    score: BF16,
                    value: E4M3,
                },
                DualContractRead {
                    score: BF16,
                    value: BF16,
                },
            ]
        );
    }

    /// A cube whose planes read keys where they lie walks a paged cache a page at a time only
    /// where a page holds a whole number of its steps, more than one; a staging cube stages one
    /// step at a time.
    #[test]
    fn a_cube_walks_pages_only_where_a_page_holds_several_whole_steps() {
        use cubek_compose::{ContractMicrokernel, CubeDualContractKind, MicrokernelNode};

        const F16: cubecl::ir::ElemType = cubecl::ir::ElemType::Float(cubecl::ir::FloatKind::F16);
        let hw = devices::m2_pro();
        let dense = AttentionRoutineProblem::dense((1, 32, 8), (1, 4096), (128, 128), F16);
        let paged = |page_size| AttentionRoutineProblem {
            cache: AttentionCacheLayout::Pages { page_size },
            ..dense
        };
        let shuffle = AttentionExecutor::settings(&hw, AttentionKernel::CubeShuffle)[0];
        let shuffle_mk = |problem: &AttentionRoutineProblem| {
            let prepared = AttentionExecutor::prepare(&hw, &shuffle, problem)
                .expect("the decode step prepares");
            let Some(MicrokernelNode::Contract(ContractMicrokernel::CubeDual(node))) =
                prepared.prepared_launch().blueprint().node_at(0)
            else {
                panic!("expected CubeDual node");
            };
            let CubeDualContractKind::Unstaged { microkernel, .. } = node.kind else {
                panic!("expected Unstaged CubeDual node");
            };
            microkernel
        };
        let page_steps = |problem: &AttentionRoutineProblem| {
            shuffle_mk(problem)
                .page_steps()
                .map(core::num::NonZeroUsize::get)
        };
        let keys = shuffle_mk(&dense).seq_kv();
        assert_eq!(page_steps(&dense), None);
        assert_eq!(page_steps(&paged(4 * keys)), Some(4));
        assert_eq!(page_steps(&paged(keys)), None);
        assert_eq!(page_steps(&paged(3 * keys / 2)), None);
        // The M2 as Metal reports it, offering its plane fragments their simdgroup matrix.
        let fragments = offering(hw, 8);
        let staged_settings =
            AttentionExecutor::settings(&fragments, AttentionKernel::CubeStaged)[0];
        let prepared = AttentionExecutor::prepare(&fragments, &staged_settings, &paged(4 * keys))
            .expect("the decode step prepares");
        let Some(MicrokernelNode::Contract(ContractMicrokernel::CubeDual(node))) =
            prepared.prepared_launch().blueprint().node_at(0)
        else {
            panic!("expected CubeDual node");
        };
        let CubeDualContractKind::Staged(microkernel) = &node.kind else {
            panic!("expected Staged CubeDual node");
        };
        let partitioning = prepared.prepared_launch().blueprint().partitioning();
        let stage_s = partitioning
            .box_of(cubecl::tile::space::ComputeScope::Plane)
            .extent(S);
        assert!(microkernel.seq_kv().is_multiple_of(stage_s));
    }

    /// Every schedule but the two hypercube shuffles and the staged cube declines a packed cache,
    /// at every setting it lists; each of those three prepares a round-only one.
    #[test]
    fn only_the_hypercube_shuffles_and_the_staged_cube_read_a_packed_cache() {
        fn reads(
            hw: &Hardware,
            kernel: AttentionKernel,
            problem: &AttentionRoutineProblem,
        ) -> bool {
            AttentionExecutor::settings(hw, kernel)
                .iter()
                .any(|settings| AttentionExecutor::prepare(hw, settings, problem).is_ok())
        }
        fn declines(hw: &Hardware, kernel: AttentionKernel, problem: &AttentionRoutineProblem) {
            for settings in AttentionExecutor::settings(hw, kernel) {
                assert_eq!(
                    AttentionExecutor::prepare(hw, &settings, problem).err(),
                    Some(ATTENTION_PACKED_UNREAD),
                    "{settings}"
                );
            }
        }
        let hw = offering(devices::h100(), 16);
        let layout = packed_layout(4, 4, KeyFixup::RoundOnly);
        let packed = AttentionRoutineProblem {
            cache: AttentionCacheLayout::Packed {
                layout,
                page_size: None,
            },
            ..qwen(1, 4096).unbounded()
        };
        assert!(reads(
            &hw,
            AttentionKernel::HypercubeLastArrivalShuffle,
            &packed
        ));
        assert!(reads(
            &hw,
            AttentionKernel::HypercubeShufflePartial,
            &packed
        ));
        assert!(reads(&hw, AttentionKernel::CubeStaged, &packed));
        declines(&hw, AttentionKernel::Unit, &packed);
        declines(&hw, AttentionKernel::CubeShuffle, &packed);
        declines(&hw, AttentionKernel::HypercubeFragmentPartial, &packed);

        // The staged cube stages its keys from one tile, which a QJL fix-up's second is not.
        let qjl = AttentionRoutineProblem {
            cache: AttentionCacheLayout::Packed {
                layout: PackedLayout {
                    fixup: KeyFixup::Qjl,
                    ..layout
                },
                page_size: None,
            },
            ..packed
        };
        for settings in AttentionExecutor::settings(&hw, AttentionKernel::CubeStaged) {
            assert_eq!(
                AttentionExecutor::prepare(&hw, &settings, &qjl).err(),
                Some(STAGED_FIXUP_UNREAD),
                "{settings}"
            );
        }
    }

    /// The settings whose step is six fragments of keys, which no power of two is a multiple of.
    const SIX_FRAGMENTS_DEEP: [&str; 2] = [
        "cube-staged-attention fragments=1x6 query=registers heads=2 planes_along_queries=2 ",
        "cube-staged-attention fragments=1x6 query=registers heads=4 planes_along_queries=2 ",
    ];

    fn assert_steps_divide(hw: &Hardware, kernel: AttentionKernel) -> usize {
        let problems = [qwen(512, 512).unbounded(), qwen(1, 4096).unbounded()];
        let mut prepared = 0;
        let listed = AttentionExecutor::settings(hw, kernel)
            .into_iter()
            .filter(|settings| {
                let name = settings.to_string();
                !SIX_FRAGMENTS_DEEP.iter().any(|deep| name.starts_with(deep))
            });
        for settings in listed {
            for problem in &problems {
                let Ok(launch) = AttentionExecutor::prepare(hw, &settings, problem) else {
                    continue;
                };
                prepared += 1;
                let step = match launch.prepared_launch().blueprint().node_at(0) {
                    Some(cubek_compose::MicrokernelNode::Contract(
                        cubek_compose::ContractMicrokernel::UnitDual(node),
                    )) => node.microkernel.seq_kv(),
                    Some(cubek_compose::MicrokernelNode::Contract(
                        cubek_compose::ContractMicrokernel::CubeDual(node),
                    )) => match &node.kind {
                        cubek_compose::CubeDualContractKind::Staged(mk) => mk.seq_kv(),
                        cubek_compose::CubeDualContractKind::Unstaged { microkernel, .. } => {
                            microkernel.seq_kv()
                        }
                    },
                    Some(cubek_compose::MicrokernelNode::Contract(
                        cubek_compose::ContractMicrokernel::HypercubeDual(node),
                    )) => match &node.kind {
                        cubek_compose::HypercubeDualContractKind::LastArrivalUnstaged {
                            microkernel,
                            ..
                        }
                        | cubek_compose::HypercubeDualContractKind::PartialUnstaged {
                            microkernel,
                            ..
                        } => microkernel.cube().seq_kv(),
                        cubek_compose::HypercubeDualContractKind::PartialStaged {
                            microkernel,
                            ..
                        }
                        | cubek_compose::HypercubeDualContractKind::LastArrivalStaged {
                            microkernel,
                            ..
                        }
                        | cubek_compose::HypercubeDualContractKind::StreamStaged {
                            microkernel,
                            ..
                        } => microkernel.cube().seq_kv(),
                    },
                    other => panic!("unexpected attention node: {other:?}"),
                };
                assert!(
                    AttentionRoutineProblem::WIDEST_STEP.is_multiple_of(step),
                    "{settings} on {hw:?} steps {step} keys"
                );
            }
        }
        prepared
    }

    /// A single position reads its group as rows of one head, every one attending every key: a
    /// causal single position placed last sees every attended key, so nothing is masked
    /// differently. Placed first, it sees the first key alone, so it keeps its own rows, as more
    /// positions do.
    #[test]
    fn a_single_position_reads_its_group_as_rows() {
        let causal = |queries| AttentionVisibility::Causal { anchor: queries };
        let last = causal(QueryPlacement::Last);
        let first = causal(QueryPlacement::First);
        assert_eq!(
            QueryDimension::new(1, last).read(4, 1, last),
            (1, 4, AttentionVisibility::All)
        );
        assert_eq!(QueryDimension::new(7, last).read(4, 7, last), (4, 7, last));
        assert_eq!(
            QueryDimension::new(1, first).read(4, 1, first),
            (4, 1, first)
        );
    }

    /// A windowed single position keeps its window as rows: every head of the group sees the
    /// last keys the window spans, whatever its row. More positions keep their own window.
    #[test]
    fn a_single_position_keeps_its_window_as_rows() {
        let window = core::num::NonZeroUsize::new(512).unwrap();
        let windowed = AttentionVisibility::new(true, Some(window), QueryPlacement::Last);
        assert_eq!(
            windowed,
            AttentionVisibility::Window {
                window_count: window,
                anchor: QueryPlacement::Last
            }
        );
        assert_eq!(
            QueryDimension::new(1, windowed).read(4, 1, windowed),
            (
                1,
                4,
                AttentionVisibility::Trailing {
                    window_count: window
                }
            )
        );
        assert_eq!(
            QueryDimension::new(7, windowed).read(4, 7, windowed),
            (4, 7, windowed)
        );
    }

    #[test]
    fn dense_causal_paged_and_packed_compile_to_attention_diamond() {
        use cubek_compose::ExecutionPlan;
        use cubek_std::devices;

        const F16: ElemType = ElemType::Float(FloatKind::F16);
        const E4M3: ElemType = ElemType::Float(FloatKind::E4M3);

        let hw = devices::h100();
        let base = AttentionRoutineProblem::dense((1, 4, 2), (16, 128), (64, 64), F16);
        let variants = [
            base.clone(),
            AttentionRoutineProblem {
                visibility: AttentionVisibility::Window {
                    window_count: core::num::NonZeroUsize::new(64).unwrap(),
                    anchor: QueryPlacement::Last,
                },
                ..base.clone()
            },
            AttentionRoutineProblem {
                cache: AttentionCacheLayout::Pages { page_size: 64 },
                ..base.clone()
            },
            AttentionRoutineProblem {
                cache: AttentionCacheLayout::Packed {
                    layout: packed_layout(4, 4, KeyFixup::Qjl),
                    page_size: None,
                },
                ..base.clone()
            },
            AttentionRoutineProblem {
                cache: AttentionCacheLayout::Packed {
                    layout: packed_layout(8, 8, KeyFixup::RoundOnly),
                    page_size: Some(64),
                },
                ..base.clone()
            },
            AttentionRoutineProblem {
                elements: super::DualContractOperands {
                    lhs: F16,
                    rhs0: E4M3,
                    rhs1: E4M3,
                    out: F16,
                },
                ..base
            },
        ];
        for problem in variants {
            let plan = ExecutionPlan::plan_composable(&hw, &problem)
                .expect("attention problem composition compiles");
            assert_eq!(plan.stages().len(), 1);
            assert!(plan.stages()[0].problem.has_dual_contraction());
        }
    }
}
