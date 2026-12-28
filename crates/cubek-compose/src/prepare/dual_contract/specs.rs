//! Pure structural specification ([`DualContractSpecs`]) extracted from a forward streaming
//! dual-contraction [`StagePlan`].

use cubecl::features::TypeUsage;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::Space;
use cubecl::tile::launch::Decline;
use cubecl::tile::layout::ElemAlignment;
use cubecl::tune::Work;
use cubek_microkernel::dual_contract::{
    B, D, DV, DualContractCacheKind, DualContractOperand, DualContractOperands,
    DualContractReading, DualContractWorkItem, G, KV, PackedCodes, Q, S,
};
use cubek_microkernel::online_softmax_merge::hypercube::HypercubeOnlineSoftmaxMergeMicrokernel;
use cubek_std::Hardware;
use cubek_std::algebra::Algebra;
use cubek_std::band::BandVisibility;
use cubek_std::operand::ProjectionKind;
use cubek_std::tensor::ELEMENT_NOT_ON_DEVICE;

use crate::planning::{ProblemNode, StagePlan};
use crate::prepare::extract::StageExtractor;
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
        page_size: usize,
    },
    /// Codebook-packed cache words with optional QJL residual fixup on `rhs0`.
    Packed(PackedCodes),
}

impl DualContractCacheLayout {
    /// Converts this layout to the microkernel's [`DualContractCacheKind`].
    pub const fn kind(self) -> DualContractCacheKind {
        match self {
            Self::Sequences => DualContractCacheKind::Sequences,
            Self::Pages { page_size } => DualContractCacheKind::Pages { page_size },
            Self::Packed(codes) => DualContractCacheKind::Packed(codes),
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
    /// Band visibility extracted from any [`MapOp::BandMask`] node (defaults to
    /// [`BandVisibility::All`]).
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
    /// `Contract(lhs, rhs0, [D]) -> Map* -> Reduce(OnlineSoftmax, [S]) -> Contract(probs, rhs1, [S])`
    /// over canonical `[B, KV, G, Q, S, D, DV]` dimensions.
    pub fn extract(stage: &StagePlan) -> Result<Self, Decline> {
        let nodes = stage.problem.nodes();
        let (score_idx, bridge_idx, value_idx) = find_dual_contract_spine(nodes)?;
        let score = &nodes[score_idx];
        let value = &nodes[value_idx];
        let ([lhs_id, rhs0_id], [_, rhs1_id], [out_id]) = (
            score.inputs.as_slice(),
            value.inputs.as_slice(),
            value.outputs.as_slice(),
        ) else {
            return Err(UNSUPPORTED_DUAL_CONTRACT_DECLINE);
        };

        let extractor = StageExtractor::new(stage);
        let lhs = extractor.extract_operand(*lhs_id, UNSUPPORTED_DUAL_CONTRACT)?;
        let rhs0 = extractor.extract_operand(*rhs0_id, UNSUPPORTED_DUAL_CONTRACT)?;
        let rhs1 = extractor.extract_operand(*rhs1_id, UNSUPPORTED_DUAL_CONTRACT)?;
        let out = extractor.extract_operand(*out_id, UNSUPPORTED_DUAL_CONTRACT)?;

        if lhs.spec.dims.as_slice() != [B, KV, G, Q, D]
            || rhs0.spec.dims.as_slice() != [B, KV, S, D]
            || rhs1.spec.dims.as_slice() != [B, KV, S, DV]
            || out.spec.dims.as_slice() != [B, KV, G, Q, DV]
        {
            return Err(UNSUPPORTED_DUAL_CONTRACT_DECLINE);
        }

        let lhs_b = lhs.binding_or(UNSUPPORTED_DUAL_CONTRACT)?;
        let rhs0_b = rhs0.binding_or(UNSUPPORTED_DUAL_CONTRACT)?;
        let rhs1_b = rhs1.binding_or(UNSUPPORTED_DUAL_CONTRACT)?;
        let out_b = out.binding_or(UNSUPPORTED_DUAL_CONTRACT)?;

        let visibility = nodes[score_idx + 1..bridge_idx]
            .iter()
            .find_map(|node| match node.problem {
                ElementaryProblem::Map(MapOp::BandMask { visibility, .. }) => Some(visibility),
                _ => None,
            })
            .unwrap_or(BandVisibility::All);
        let cache = match (rhs0_b.codebook, rhs1_b.codebook, &rhs0.spec.projection) {
            (Some(keys), Some(values), _) => DualContractCacheLayout::Packed(PackedCodes {
                key_bits: keys.value_bits.into(),
                value_bits: values.value_bits.into(),
                key_lookups: 1 + usize::from(keys.has_qjl_residual),
            }),
            (Some(_), None, _) | (None, Some(_), _) => {
                return Err(UNSUPPORTED_DUAL_CONTRACT_DECLINE);
            }
            (
                None,
                None,
                ProjectionKind::Paged {
                    page_size_count, ..
                },
            ) => DualContractCacheLayout::Pages {
                page_size: *page_size_count as usize,
            },
            (None, None, _) => DualContractCacheLayout::Sequences,
        };
        let queries = match lhs.spec.projection {
            ProjectionKind::RunDelimited {
                total_extent_count, ..
            } => DualContractQueryLayout::RunDelimited { total_extent_count },
            _ => DualContractQueryLayout::Dense,
        };

        let rounded = lhs_b.rounded_tf32 || rhs0_b.rounded_tf32 || rhs1_b.rounded_tf32;
        let reading = match rounded {
            true => DualContractReading::Rounded,
            false => DualContractReading::AsStored,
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

    /// Validates that all non-step extents (and total ragged row count when `RunDelimited`) are
    /// non-zero.
    ///
    /// # Errors
    ///
    /// Returns [`DUAL_CONTRACT_EXTENT_EMPTY`] if any required extent is zero.
    pub fn admit_extents(&self) -> Result<(), Decline> {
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
        match extents.contains(&0) {
            true => Err(DUAL_CONTRACT_EXTENT_EMPTY),
            false => Ok(()),
        }
    }

    /// Validates that `hw` supports arithmetic and buffer storage for `lhs` and buffer storage for
    /// `rhs0`, `rhs1`, and `out`.
    ///
    /// # Errors
    ///
    /// Returns [`ELEMENT_NOT_ON_DEVICE`] when any operand element is unsupported on `hw`.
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
        let pairs = queries.saturating_mul(self.key_count);
        let bytes = queries
            .saturating_mul(self.head_dim_count)
            .saturating_mul(self.elements.get(DualContractOperand::Lhs).size())
            .saturating_add(
                keys.saturating_mul(self.head_dim_count)
                    .saturating_mul(self.elements.get(DualContractOperand::Rhs0).size()),
            )
            .saturating_add(
                keys.saturating_mul(self.value_dim_count)
                    .saturating_mul(self.elements.get(DualContractOperand::Rhs1).size()),
            )
            .saturating_add(
                queries
                    .saturating_mul(self.value_dim_count)
                    .saturating_mul(self.elements.get(DualContractOperand::Out).size()),
            );
        Work {
            compute_ops: 2usize
                .saturating_mul(pairs)
                .saturating_mul(self.head_dim_count.saturating_add(self.value_dim_count)),
            bytes,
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

    /// The codes the cache operands are stored as, where they are codebook-packed words.
    pub fn packed_codes(&self) -> Option<PackedCodes> {
        match self.cache {
            DualContractCacheLayout::Packed(codes) => Some(codes),
            DualContractCacheLayout::Sequences | DualContractCacheLayout::Pages { .. } => None,
        }
    }

    /// Returns whether the cache operands are stored as codebook-packed words.
    pub fn is_packed_cache(&self) -> bool {
        self.packed_codes().is_some()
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
        match self.is_packed_cache() {
            true => Err(DUAL_CONTRACT_PACKED_UNREAD),
            false => Ok(()),
        }
    }

    /// Validates that left-hand rows are dense rather than ragged `RunDelimited`.
    ///
    /// # Errors
    ///
    /// Returns [`DUAL_CONTRACT_PACKED_QUERIES_UNREAD`] when rows are ragged.
    pub fn admit_dense_queries(&self) -> Result<(), Decline> {
        match self.is_ragged_queries() {
            true => Err(DUAL_CONTRACT_PACKED_QUERIES_UNREAD),
            false => Ok(()),
        }
    }

    /// Validates staged cube cache support, returning `true` when codebook-packed without QJL
    /// residual fixup.
    ///
    /// # Errors
    ///
    /// Returns [`DUAL_CONTRACT_STAGED_FIXUP_UNREAD`] when a codebook cache carries QJL fixup.
    pub fn admit_staged_cache(&self) -> Result<bool, Decline> {
        match self.packed_codes() {
            Some(codes) if codes.key_lookups > 1 => Err(DUAL_CONTRACT_STAGED_FIXUP_UNREAD),
            Some(_) => Ok(true),
            None => Ok(false),
        }
    }
}

fn find_dual_contract_spine(nodes: &[ProblemNode]) -> Result<(usize, usize, usize), Decline> {
    let (score, bridge, value) = nodes.iter().enumerate().try_fold(
        (None, None, None),
        |(score, bridge, value), (idx, node)| match (&node.problem, score, bridge, value) {
            (ElementaryProblem::Contract { dims, .. }, None, None, None)
                if dims.as_slice() == [D] =>
            {
                Ok((Some(idx), None, None))
            }
            (
                ElementaryProblem::Reduce {
                    algebra: Algebra::OnlineSoftmax,
                    dims,
                    runtime_k_input: None,
                },
                Some(_),
                None,
                None,
            ) if dims.as_slice() == [S] => Ok((score, Some(idx), None)),
            (
                ElementaryProblem::Reduce {
                    algebra: Algebra::OnlineSoftmax,
                    dims,
                    runtime_k_input: None,
                },
                Some(_),
                Some(_),
                _,
            ) if dims.as_slice() == [S] => Ok((score, bridge, value)),
            (ElementaryProblem::Contract { dims, .. }, Some(_), Some(_), None)
                if dims.as_slice() == [S] =>
            {
                Ok((score, bridge, Some(idx)))
            }
            (ElementaryProblem::Map(_), _, _, _) => Ok((score, bridge, value)),
            _ => Err(UNSUPPORTED_DUAL_CONTRACT_DECLINE),
        },
    )?;
    match (score, bridge, value) {
        (Some(s), Some(b), Some(v)) => Ok((s, b, v)),
        _ => Err(UNSUPPORTED_DUAL_CONTRACT_DECLINE),
    }
}
