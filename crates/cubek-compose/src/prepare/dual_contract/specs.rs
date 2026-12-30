//! Pure structural specification ([`DualContractSpecs`]) extracted from a forward streaming
//! dual-contraction [`StagePlan`].

use cubecl::features::TypeUsage;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::launch::Decline;
use cubecl::tile::layout::ElemAlignment;
use cubecl::tile::{Dimension, Semiring, Space};
use cubecl::tune::Work;
use cubek_microkernel::dual_contract::{
    B, D, DV, DualContractCacheKind, DualContractOperands, DualContractReading,
    DualContractWorkItem, G, KV, Q, S,
};
use cubek_microkernel::online_softmax_merge::hypercube::HypercubeOnlineSoftmaxMergeMicrokernel;
use cubek_std::Hardware;
use cubek_std::algebra::Algebra;
use cubek_std::band::BandVisibility;
use cubek_std::operand::{OperandBindingSpec, OperandSpec, ProjectionKind, TensorId};
use cubek_std::tensor::ELEMENT_NOT_ON_DEVICE;

use crate::planning::{ProblemNode, StagePlan};
use crate::prepare::extract::{ExtractedOperand, StageExtractor};
use crate::problem::{ElementaryProblem, MapOp};

/// Decline when a dual-contraction problem has an empty batch, head, row, or feature extent.
pub const DUAL_CONTRACT_EXTENT_EMPTY: Decline = Decline::Unserved {
    why: "a dual-contraction stage requires non-zero batch, head, row, and feature extents",
};

/// Decline when a word-packed float operand settles on a width that does not cover whole `u32`
/// words.
pub const DUAL_CONTRACT_WORD_ALIGNMENT_UNMET: Decline = Decline::Unserved {
    why: "a float operand decoded from u32 words must bind at a positive multiple of the values \
          packed per u32 word",
};

/// Decline when a float-only dual-contraction routine is handed a codebook-packed cache.
pub const DUAL_CONTRACT_PACKED_UNREAD: Decline = Decline::Unserved {
    why: "this dual-contraction routine reads float operands, not a codebook-packed cache",
};

/// Decline when a routine that does not support ragged `RunDelimited` rows is handed one.
pub const DUAL_CONTRACT_PACKED_QUERIES_UNREAD: Decline = Decline::Unserved {
    why: "this dual-contraction routine does not serve ragged run-delimited rows",
};

/// Decline when a staged cube dual contraction is handed a codebook cache with QJL residual fixup.
pub const DUAL_CONTRACT_STAGED_FIXUP_UNREAD: Decline = Decline::Unserved {
    why: "staged cube dual contraction stages packed steps from one tile, and QJL fixup is a second",
};

/// Decline when staged cube planes transpose a codebook-packed cache.
pub const DUAL_CONTRACT_STAGED_PACKED_TRANSPOSED: Decline = Decline::Unserved {
    why: "a codebook-packed cache binds as stored, and these planes read a side along steps",
};

/// Decline when a last-arrival merge runs on hardware where cubes cannot observe one another's
/// stores within a launch.
pub const DUAL_CONTRACT_CUBES_UNMET: Decline = HypercubeOnlineSoftmaxMergeMicrokernel::CUBES_UNMET;

/// Decline when a split-step hypercube routine is asked for fewer than two cubes along steps.
pub const DUAL_CONTRACT_ONE_CUBE: Decline = Decline::Unserved {
    why: "splitting a box's steps across cubes requires at least two cubes along the step axis",
};

/// Decline when a hypercube dual contraction needs scratch workspace and none is attached.
pub const DUAL_CONTRACT_WORKSPACE_ABSENT: Decline = Decline::Unserved {
    why: "this dual-contraction launch requires a caller workspace and none is attached",
};

/// Decline when an attached caller workspace holds fewer bytes than required.
pub const DUAL_CONTRACT_WORKSPACE_SHORT: Decline = Decline::Unserved {
    why: "the attached workspace holds fewer bytes than this dual-contraction launch requires",
};

/// Decline when required workspace buffers exceed the device's largest single allocation.
pub const DUAL_CONTRACT_WORKSPACE_PAST_DEVICE: Decline = Decline::Unserved {
    why: "this dual-contraction launch's scratch buffers exceed the device's largest allocation",
};

/// Decline when a streaming hypercube dual contraction runs on a device reporting no worker count.
pub const DUAL_CONTRACT_STREAM_UNSIZED: Decline = Decline::Unserved {
    why: "the streaming hypercube routine sizes its grid by device workers, which are unreported",
};

/// Decline when a streaming hypercube dual contraction keeps fragment scores across multiple step
/// runs.
pub const DUAL_CONTRACT_STREAM_SCORE_RUNS: Decline = Decline::Unserved {
    why: "the streaming hypercube routine keeps fragment scores only when values contract a stage \
          in one call",
};

const UNSUPPORTED_DUAL_CONTRACT: &str =
    "stage does not match a forward streaming dual-contraction graph";
const UNSUPPORTED_DUAL_CONTRACT_DECLINE: Decline = Decline::Unserved {
    why: UNSUPPORTED_DUAL_CONTRACT,
};

/// Physical layout of the step-indexed cache operands (`rhs0`, `rhs1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DualContractCacheLayout {
    /// Dense sequence buffers `[B, KV, S, D/DV]`.
    Sequences,
    /// Paged cache pools indexed by a per-sequence page table.
    Pages {
        /// Positions per physical cache page.
        page_size_count: usize,
    },
    /// Codebook-packed cache words with optional QJL residual fixup on `rhs0`.
    Packed {
        /// Whether `rhs0` carries a separate QJL residual fixup buffer.
        has_qjl_residual: bool,
    },
}

impl DualContractCacheLayout {
    /// Converts this layout to the microkernel's [`DualContractCacheKind`].
    pub const fn kind(self) -> DualContractCacheKind {
        match self {
            Self::Sequences => DualContractCacheKind::Sequences,
            Self::Pages { page_size_count } => DualContractCacheKind::Pages {
                page_size: page_size_count,
            },
            Self::Packed { .. } => DualContractCacheKind::Packed,
        }
    }
}

/// Physical layout of the left-hand rows (`lhs`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DualContractQueryLayout {
    /// Uniform dense rows `[B, KV, G, Q, D]`.
    Dense,
    /// Ragged sequences packed end-to-end with cumulative run ends and optional host total count.
    RunDelimited {
        /// Total row count across all sequences when supplied by the caller (`None` falls back to
        /// `batch_count * query_count`).
        total_extent_count: Option<usize>,
    },
}

/// Pure geometry, element, alignment, visibility, and projection specification extracted from a
/// forward streaming dual-contraction [`StagePlan`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DualContractSpecs {
    /// Number of sequences in the batch (`B`).
    pub batch_count: usize,
    /// Number of key/value heads (`KV`).
    pub kv_head_count: usize,
    /// Number of left-hand group heads per key/value head (`G`).
    pub group_count: usize,
    /// Number of rows per sequence (`Q`, or longest run when `RunDelimited`).
    pub query_count: usize,
    /// Step-axis buffer capacity (`S`).
    pub key_count: usize,
    /// First-contraction feature dimension (`D`).
    pub head_dim_count: usize,
    /// Second-contraction output feature dimension (`DV`).
    pub value_dim_count: usize,
    /// Band visibility extracted from any band-mask node (defaults to [`BandVisibility::All`]).
    pub visibility: BandVisibility,
    /// Storage elements for `[lhs, rhs0, rhs1, out]`.
    pub elements: DualContractOperands<ElemType>,
    /// Element-stride alignments for `[lhs, rhs0, rhs1, out]`.
    pub elem_alignments: DualContractOperands<ElemAlignment>,
    /// Buffer start byte offsets for `[lhs, rhs0, rhs1, out]`.
    pub start_bytes: DualContractOperands<u64>,
    /// Physical cache layout (`Sequences`, `Pages`, or `Packed`).
    pub cache: DualContractCacheLayout,
    /// Physical row layout (`Dense` or `RunDelimited`).
    pub queries: DualContractQueryLayout,
    /// Whether `f32` inputs may round to `tf32` on tensor-core instructions.
    pub reading: DualContractReading,
}

impl DualContractSpecs {
    /// Accumulator element used across all streaming dual-contraction microkernels (`f32`).
    pub const SUM: ElemType = ElemType::Float(FloatKind::F32);

    /// Structurally extracts a forward dual-contraction specification from `stage`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] if `stage` does not match
    /// `Contract(lhs, rhs0, [D]) -> Mul(scalar)? -> BandMask? -> Reduce(OnlineSoftmax, [S])
    /// -> Contract(probs, rhs1, [S])` over canonical `[B, KV, G, Q, S, D, DV]` dimensions, with the
    /// second contraction's result as its only output.
    pub fn extract(stage: &StagePlan) -> Result<Self, Decline> {
        let nodes = stage.problem.nodes();
        let (score_idx, value_idx, visibility) =
            find_dual_contract_spine(nodes, stage.problem.operands())?;
        let (Some((lhs_id, rhs0_id, _)), Some((_, rhs1_id, out_id))) =
            (nodes[score_idx].binary_io(), nodes[value_idx].binary_io())
        else {
            return Err(UNSUPPORTED_DUAL_CONTRACT_DECLINE);
        };
        if !stage.problem.has_only_output(out_id) {
            return Err(UNSUPPORTED_DUAL_CONTRACT_DECLINE);
        }

        let extractor = StageExtractor::new(stage);
        let (lhs, lhs_b) = extract_bound_operand(&extractor, lhs_id, &[B, KV, G, Q, D])?;
        let (rhs0, rhs0_b) = extract_bound_operand(&extractor, rhs0_id, &[B, KV, S, D])?;
        let (_, rhs1_b) = extract_bound_operand(&extractor, rhs1_id, &[B, KV, S, DV])?;
        let (_, out_b) = extract_bound_operand(&extractor, out_id, &[B, KV, G, Q, DV])?;

        let cache = extract_cache_layout(rhs0, rhs0_b);
        let queries = lhs
            .run_delimited()
            .map_or(DualContractQueryLayout::Dense, |(_, total_extent_count)| {
                DualContractQueryLayout::RunDelimited { total_extent_count }
            });
        let reading = if lhs_b.rounded_tf32 || rhs0_b.rounded_tf32 || rhs1_b.rounded_tf32 {
            DualContractReading::Rounded
        } else {
            DualContractReading::AsStored
        };
        let space = stage.problem.space();
        Ok(Self {
            batch_count: space.extent(B),
            kv_head_count: space.extent(KV),
            group_count: space.extent(G),
            query_count: space.extent(Q),
            key_count: space.extent(S),
            head_dim_count: space.extent(D),
            value_dim_count: space.extent(DV),
            visibility,
            elements: DualContractOperands {
                lhs: lhs_b.storage_elem,
                rhs0: rhs0_b.storage_elem,
                rhs1: rhs1_b.storage_elem,
                out: out_b.storage_elem,
            },
            elem_alignments: DualContractOperands {
                lhs: lhs_b.placement.elem_alignment,
                rhs0: rhs0_b.placement.elem_alignment,
                rhs1: rhs1_b.placement.elem_alignment,
                out: out_b.placement.elem_alignment,
            },
            start_bytes: DualContractOperands {
                lhs: lhs_b.placement.start_bytes,
                rhs0: rhs0_b.placement.start_bytes,
                rhs1: rhs1_b.placement.start_bytes,
                out: out_b.placement.start_bytes,
            },
            cache,
            queries,
            reading,
        })
    }

    /// Validates that non-step extents are non-zero and `hw` supports all operand storage types.
    ///
    /// # Errors
    ///
    /// Returns [`DUAL_CONTRACT_EXTENT_EMPTY`] or [`ELEMENT_NOT_ON_DEVICE`] when checks fail.
    pub fn admit_base(&self, hw: &Hardware) -> Result<(), Decline> {
        let total_rows = self.ragged_total_count().unwrap_or(self.query_count);
        let extents = [
            self.batch_count,
            self.kv_head_count,
            self.group_count,
            self.query_count,
            total_rows,
            self.head_dim_count,
            self.value_dim_count,
        ];
        if extents.contains(&0) {
            return Err(DUAL_CONTRACT_EXTENT_EMPTY);
        }
        let usage = |element| hw.properties.features.type_usage(element);
        let computed =
            usage(self.elements.lhs).is_superset(TypeUsage::Arithmetic | TypeUsage::Buffer);
        let stored = [self.elements.rhs0, self.elements.rhs1, self.elements.out]
            .into_iter()
            .all(|side| usage(side).contains(TypeUsage::Buffer));
        if !(computed && stored) {
            return Err(ELEMENT_NOT_ON_DEVICE);
        }
        Ok(())
    }

    /// Validates base extents/elements, float cache storage, and dense left-hand rows.
    ///
    /// # Errors
    ///
    /// Returns [`DUAL_CONTRACT_EXTENT_EMPTY`], [`ELEMENT_NOT_ON_DEVICE`],
    /// [`DUAL_CONTRACT_PACKED_UNREAD`], or [`DUAL_CONTRACT_PACKED_QUERIES_UNREAD`].
    pub fn admit_float_dense(&self, hw: &Hardware) -> Result<(), Decline> {
        self.admit_base(hw)?;
        self.admit_float_cache()?;
        if self.is_ragged_queries() {
            return Err(DUAL_CONTRACT_PACKED_QUERIES_UNREAD);
        }
        Ok(())
    }

    /// Builds the [`DualContractWorkItem`] passed to forward dual-contraction microkernels.
    pub fn work_item(&self) -> DualContractWorkItem {
        DualContractWorkItem {
            elements: self.elements,
            sum: Self::SUM,
            reading: self.reading,
            cache: self.cache.kind(),
            group: self.group_count,
            head_dim: self.head_dim_count,
            val_dim: self.value_dim_count,
        }
    }

    /// Returns the full coordinate [`Space`] over `[B, KV, G, Q, S, D, DV]`.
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

    /// Returns the total logical output element count.
    pub fn output_element_count(&self) -> usize {
        self.batch_count
            .saturating_mul(self.kv_head_count)
            .saturating_mul(self.group_count)
            .saturating_mul(self.query_count)
            .saturating_mul(self.value_dim_count)
    }

    /// Returns the analytical compute and memory demand for this dual contraction.
    pub fn demand(&self) -> Work {
        let heads = self.kv_head_count.saturating_mul(self.group_count);
        let queries = self
            .batch_count
            .saturating_mul(heads)
            .saturating_mul(self.query_count);
        let keys = self
            .batch_count
            .saturating_mul(self.kv_head_count)
            .saturating_mul(self.key_count);
        let q_bytes = queries.saturating_mul(
            self.head_dim_count
                .saturating_mul(self.elements.lhs.size())
                .saturating_add(
                    self.value_dim_count
                        .saturating_mul(self.elements.out.size()),
                ),
        );
        let k_bytes = keys.saturating_mul(
            self.head_dim_count
                .saturating_mul(self.elements.rhs0.size())
                .saturating_add(
                    self.value_dim_count
                        .saturating_mul(self.elements.rhs1.size()),
                ),
        );
        Work {
            compute_ops: 2usize
                .saturating_mul(queries.saturating_mul(self.key_count))
                .saturating_mul(self.head_dim_count.saturating_add(self.value_dim_count)),
            bytes: q_bytes.saturating_add(k_bytes),
        }
    }

    /// Returns the total `RunDelimited` row count when ragged rows are active.
    pub fn ragged_total_count(&self) -> Option<usize> {
        match self.queries {
            DualContractQueryLayout::Dense => None,
            DualContractQueryLayout::RunDelimited { total_extent_count } => Some(
                total_extent_count
                    .unwrap_or_else(|| self.batch_count.saturating_mul(self.query_count)),
            ),
        }
    }

    /// Returns whether the cache operands are stored as codebook-packed words.
    pub fn is_packed_cache(&self) -> bool {
        matches!(self.cache.kind(), DualContractCacheKind::Packed)
    }

    /// Returns whether left-hand rows use ragged `RunDelimited` layout.
    pub fn is_ragged_queries(&self) -> bool {
        self.ragged_total_count().is_some()
    }

    /// Validates that the cache is stored as floating-point tensors rather than codebook words.
    ///
    /// # Errors
    ///
    /// Returns [`DUAL_CONTRACT_PACKED_UNREAD`] when the cache is codebook-packed.
    pub fn admit_float_cache(&self) -> Result<(), Decline> {
        if self.is_packed_cache() {
            return Err(DUAL_CONTRACT_PACKED_UNREAD);
        }
        Ok(())
    }

    /// Validates staged cube cache support, returning `true` when codebook-packed without QJL
    /// residual fixup.
    ///
    /// # Errors
    ///
    /// Returns [`DUAL_CONTRACT_STAGED_FIXUP_UNREAD`] when a codebook cache carries QJL fixup.
    pub fn admit_staged_cache(&self) -> Result<bool, Decline> {
        match self.cache {
            DualContractCacheLayout::Packed {
                has_qjl_residual: true,
            } => Err(DUAL_CONTRACT_STAGED_FIXUP_UNREAD),
            DualContractCacheLayout::Packed {
                has_qjl_residual: false,
            } => Ok(true),
            DualContractCacheLayout::Sequences | DualContractCacheLayout::Pages { .. } => Ok(false),
        }
    }
}

fn extract_bound_operand<'a>(
    extractor: &StageExtractor<'a>,
    id: TensorId,
    expected_dims: &[Dimension],
) -> Result<(ExtractedOperand<'a>, &'a OperandBindingSpec), Decline> {
    let operand = extractor.extract_operand(id, UNSUPPORTED_DUAL_CONTRACT)?;
    operand.require_dims(expected_dims, UNSUPPORTED_DUAL_CONTRACT)?;
    let binding = operand.binding_or(UNSUPPORTED_DUAL_CONTRACT)?;
    Ok((operand, binding))
}

fn extract_cache_layout(
    rhs0: ExtractedOperand<'_>,
    rhs0_b: &OperandBindingSpec,
) -> DualContractCacheLayout {
    match (rhs0_b.codebook, &rhs0.spec.projection) {
        (Some(cb), _) => DualContractCacheLayout::Packed {
            has_qjl_residual: cb.has_qjl_residual,
        },
        (
            None,
            ProjectionKind::Paged {
                page_size_count, ..
            },
        ) => DualContractCacheLayout::Pages {
            page_size_count: *page_size_count as usize,
        },
        (None, _) => DualContractCacheLayout::Sequences,
    }
}

/// The part of the score chain that the nodes walked so far have formed.
#[derive(Debug, Clone, Copy, Default)]
struct Spine {
    score: Option<usize>,
    value: Option<usize>,
    /// The scores as the last map of the chain left them.
    scores: Option<TensorId>,
    is_scaled: bool,
    visibility: Option<BandVisibility>,
    /// Output of the softmax over `scores`.
    probs: Option<TensorId>,
}

fn find_dual_contract_spine(
    nodes: &[ProblemNode],
    operands: &[OperandSpec],
) -> Result<(usize, usize, BandVisibility), Decline> {
    let spine = nodes
        .iter()
        .enumerate()
        .try_fold(Spine::default(), |spine, node| {
            step_spine(operands, spine, node)
        })?;
    match (spine.score, spine.value) {
        (Some(score), Some(value)) => Ok((
            score,
            value,
            spine.visibility.unwrap_or(BandVisibility::All),
        )),
        _ => Err(UNSUPPORTED_DUAL_CONTRACT_DECLINE),
    }
}

fn step_spine(
    operands: &[OperandSpec],
    spine: Spine,
    (idx, node): (usize, &ProblemNode),
) -> Result<Spine, Decline> {
    let reads_scores = spine.scores.is_some() && node.inputs.first().copied() == spine.scores;
    match &node.problem {
        p if spine.scores.is_none() && is_sum_prod_over(p, D) => Ok(Spine {
            score: Some(idx),
            scores: node.sole_output(),
            ..spine
        }),
        p if p.as_map() == Some(MapOp::Mul)
            && !spine.is_scaled
            && spine.visibility.is_none()
            && spine.probs.is_none()
            && is_scaling(node, spine.scores, operands) =>
        {
            Ok(Spine {
                is_scaled: true,
                scores: node.sole_output(),
                ..spine
            })
        }
        p if p.band_visibility().is_some()
            && spine.visibility.is_none()
            && spine.probs.is_none()
            && reads_scores =>
        {
            Ok(Spine {
                visibility: p.band_visibility(),
                scores: node.sole_output(),
                ..spine
            })
        }
        p if spine.probs.is_none() && reads_scores && is_step_softmax(p) => Ok(Spine {
            probs: node.sole_output(),
            ..spine
        }),
        p if spine.value.is_none()
            && is_sum_prod_over(p, S)
            && spine.probs.is_some()
            && node.inputs.first().copied() == spine.probs =>
        {
            Ok(Spine {
                value: Some(idx),
                ..spine
            })
        }
        _ => Err(UNSUPPORTED_DUAL_CONTRACT_DECLINE),
    }
}

fn is_sum_prod_over(problem: &ElementaryProblem, dim: Dimension) -> bool {
    problem
        .as_contract()
        .is_some_and(|c| c.semiring == Semiring::SumProd && c.dims == [dim])
}

fn is_step_softmax(problem: &ElementaryProblem) -> bool {
    problem.as_reduce().is_some_and(|r| {
        r.algebra == Algebra::OnlineSoftmax && r.dims == [S] && r.runtime_k_input.is_none()
    })
}

fn is_scaling(node: &ProblemNode, scores: Option<TensorId>, operands: &[OperandSpec]) -> bool {
    let is_scalar = |id| {
        operands
            .iter()
            .any(|spec| spec.id == id && spec.dims.is_empty())
    };
    node.binary_io().is_some_and(|(lhs, rhs, _)| {
        (Some(lhs) == scores && is_scalar(rhs)) || (Some(rhs) == scores && is_scalar(lhs))
    })
}
