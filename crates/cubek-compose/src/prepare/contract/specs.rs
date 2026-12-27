//! Structural extraction of tiled contraction problems, views, partitioning, and shared validation.

use std::borrow::Cow;

use cubecl::CubeCount;
use cubecl::ir::{ElemType, FloatKind, UIntKind};
use cubecl::quant::scheme::QuantStore;
use cubecl::tile::launch::{CopyEngine, Decline, VectorRequirement, Vectorization};
use cubecl::tile::layout::ElemAlignment;
use cubecl::tile::space::{ComputeScope, Coverage, CubeOrder, PlaneOrder};
use cubecl::tile::{Dimension, Level, Levels, Partitioning, Semiring, Space};
use cubecl::zspace::metadata::Metadata;
use cubek_microkernel::matmul::cube::MatmulCubeSpace;
use cubek_microkernel::matmul::{
    MatmulBlocks, MatmulBuffers, MatmulDestination, MatmulDimensions, MatmulDimensionsKind,
    MatmulLayout, MatmulMicrokernel, MatmulOperand, MatmulOperands, MatmulReading, MatmulRows,
    MatmulRowsKind, MatmulStage, MatmulStatement, MatmulStoredTile, MatmulWorkItem,
};
use cubek_std::Hardware;
use cubek_std::layout::stored::{
    BlockScales, Operand, OuterScale, OuterScaleSpread, Packing, StoredInput,
};
use cubek_std::layout::tile_order::{self, TileOrder};
use cubek_std::layout::{BindingOrder, ColumnRoles};
use cubek_std::matmul_dimensions::{EXPERT, K, KB, KI, M, MB, MI, N, NB, NI, S, blocked};
use cubek_std::microkernel::{CubeStaging, OperandSource};
use cubek_std::operand::{InlineDims, OperandBindingSpec, ProjectionKind};
use cubek_std::routine::{CubeResources, Grid};
use cubek_std::scope::Scope;
use cubek_std::sink::SinkContract;

use super::block_scaled::MATMUL_SCALE_WORDS_IN_TILES;
use super::epilogue::{RegionEpilogueExtractor, RegionEpilogueSpec, RegionEstimateShape};
use crate::launch::contract_meta::ContractBindMeta;
use crate::planning::{
    ContractMicrokernel, CubeRegionContractKind, CubeRegionContractNode, MicrokernelNode, StagePlan,
};
use crate::prepare::extract::{StageExtractor, StageLaunch};
use crate::problem::ElementaryProblem;

/// Packed quantization word element type (`u32`).
pub const PACKED_WORD: ElemType = ElemType::UInt(UIntKind::U32);

/// Element type a packed operand's words unpack into when staged or contracted as float.
pub const PACKED_FLOAT_ELEM: ElemType = ElemType::Float(FloatKind::F32);

/// Float element types supported for packed-weight dequantization and contraction.
pub const PACKED_FLOAT_ELEMENTS: [ElemType; 3] = [
    ElemType::Float(FloatKind::F16),
    ElemType::Float(FloatKind::BF16),
    ElemType::Float(FloatKind::F32),
];

/// Declined when a tiled contraction stage is not a supported non-windowed `SumProd` contraction.
pub const TILED_CONTRACT_UNSUPPORTED: Decline = Decline::Unserved {
    why: "stage is not a supported tiled contraction",
};

/// Declined when a plain-only contraction routine receives a packed operand.
pub const MATMUL_PACKED_UNSUPPORTED: Decline = Decline::Unserved {
    why: "packed inputs are not served by this contraction routine",
};

/// Declined when a contraction routine requiring a single column role receives paired roles.
pub const MATMUL_ROLES_UNSUPPORTED: Decline = Decline::Unserved {
    why: "multi-role weights are not served by this contraction routine",
};

/// Declined when a contraction routine does not support indexed/slabbed/run-delimited tables.
pub const MATMUL_INDEX_UNREAD: Decline = Decline::Unserved {
    why: "indexed or slabbed contraction tables are not served by this routine",
};

/// Declined when a whole-rows contraction receives a strided rhs layout.
pub const MATMUL_WHOLE_ROWS_RHS_LAYOUT_UNSUPPORTED: Decline = Decline::Unserved {
    why: "a contraction holding every row whole requires a contiguous row or column rhs",
};

/// Declined when a whole-rows contraction receives an rhs held per batch.
pub const MATMUL_WHOLE_ROWS_WEIGHT_PER_BATCH: Decline = Decline::Unserved {
    why: "a matmul holding every row whole reads one rhs matrix against every row, so it reads no rhs held per batch",
};

/// Declined when a whole-rows contraction receives unmerged batches on lhs or out.
pub const MATMUL_WHOLE_ROWS_BATCHES_UNMERGED: Decline = Decline::Unserved {
    why: "a matmul holding every row whole merges an lhs's batches into rows, so it reads an lhs and an output holding every batch",
};

/// Declined when two packed inputs have different `K` scale block sizes.
pub const MATMUL_PACKED_BLOCKS_DISAGREE: Decline = Decline::Unserved {
    why: "two packed operands are read in one block-split space, so their scales group k alike",
};

/// Declined when grouped rows target anything other than a direct buffer.
pub const MATMUL_GROUPED_ROWS_BUFFER_ONLY: Decline = Decline::Unserved {
    why: "grouped rows write directly into a buffer, not through an attached sink",
};

/// Declined when a unit routine receives grouped rows.
pub const MATMUL_GROUPED_ROWS_UNREAD: Decline = Decline::Unserved {
    why: "grouped rows are not read by unit contraction routines",
};

/// Declined when grouped rows request a non-row-major cube order.
pub const MATMUL_GROUPED_ROWS_SWIZZLED: Decline = Decline::Unserved {
    why: "grouped rows require row-major cube ordering",
};

/// Declined when a cube's row extent does not match the grouped-rows max row extent.
pub const MATMUL_BOX_OTHER_THAN_ROW_GROUP: Decline = Decline::Unserved {
    why: "grouped rows require each cube's row box to equal the row-group extent",
};

/// Declined when a packed input carries per-slab-row outer scales that cannot be indexed from sums.
pub const MATMUL_OUTER_SCALES_UNSUPPORTED: Decline = Decline::Unserved {
    why: "per-slab-row outer scales on a stacked packed input are not supported",
};

/// Declined when a storage-tiled packed input overhangs an addressed dimension on a static storage
/// tile window.
pub const MATMUL_STORAGE_TILE_OVERHANGS: Decline = Decline::Unserved {
    why: "a storage-tiled packed input overhangs an addressed dimension inside a contiguous storage tile",
};

/// Declined when a packed walk overhangs `KB` or `KI`.
pub const MATMUL_PACKED_WALK_PAST_K: Decline = Decline::Unserved {
    why: "a packed contraction walk cannot overhang K blocks",
};

/// Declined when a routine requiring zero-free extents receives a zero extent.
pub const MATMUL_ZERO_EXTENT_UNSUPPORTED: Decline = Decline::Unserved {
    why: "this contraction routine requires positive extents along all dimensions",
};

/// Declined when a hypercube routine requires `Atomic<u32>` add + load/store support.
pub const MATMUL_ATOMIC_U32_UNSUPPORTED: Decline = Decline::Unserved {
    why: "last-arrival synchronization requires global u32 atomic add and load-store",
};

/// Declined when a hypercube routine requires a caller-owned workspace and none is provided.
pub const MATMUL_WORKSPACE_REQUIRED: Decline = Decline::Unserved {
    why: "last-arrival contraction requires a workspace",
};

/// Declined when the provided workspace budget is smaller than the required partials/arrivals.
pub const MATMUL_WORKSPACE_TOO_SMALL: Decline = Decline::Unserved {
    why: "workspace budget is too small for last-arrival partials and arrival counters",
};

/// Declined when a routine requiring a packed rhs receives a plain float rhs.
pub const MATMUL_STREAMED_INPUT_FLOAT: Decline = Decline::Unserved {
    why: "this routine expects a packed input rather than a plain float tensor",
};

/// Declined when an unverified float element type is requested for packed dequantization.
pub const MATMUL_PACKED_FLOAT_ELEMENT_UNVERIFIED: Decline = Decline::Unserved {
    why: "packed dequantization serves f16, bf16, and f32 float outputs only",
};

/// How grouped rows read their lhs operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TiledGroupedLhs {
    /// Contiguous runs delimited by row-group ends.
    Runs,
    /// Rows gathered through a per-row index table.
    Gathered,
}

/// How a slabbed (MoE) contraction maps rows to slabs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TiledSlabRows {
    /// One slab selected per batch entry.
    PerBatch,
    /// Variable-length row groups delimited by an ends table.
    Grouped {
        /// How lhs rows are addressed within each group.
        lhs: TiledGroupedLhs,
    },
}

/// Table-indexed or slabbed addressing extracted structurally from operand [`ProjectionKind`]s.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TiledIndex {
    /// Stacked rhs slabs selected by table along `slab_dim`.
    Slab {
        /// Dimension indexing the slab stack (typically `EXPERT`).
        slab_dim: Dimension,
        /// Number of slabs in the stack.
        slabs: usize,
        /// Per-batch vs grouped-rows addressing mode.
        rows: TiledSlabRows,
    },
    /// Contraction along `K` delimited by a per-batch run table.
    RunOfK,
}

impl TiledIndex {
    /// Returns the stacked slab dimension and count when this index selects slabs.
    pub const fn dimension(self) -> Option<(Dimension, usize)> {
        match self {
            Self::Slab {
                slab_dim, slabs, ..
            } => Some((slab_dim, slabs)),
            Self::RunOfK => None,
        }
    }

    /// Returns the grouped lhs addressing mode when this index groups rows.
    pub const fn grouped_lhs(self) -> Option<TiledGroupedLhs> {
        match self {
            Self::Slab {
                rows: TiledSlabRows::Grouped { lhs },
                ..
            } => Some(lhs),
            Self::Slab {
                rows: TiledSlabRows::PerBatch,
                ..
            }
            | Self::RunOfK => None,
        }
    }

    /// Returns the dimension each operand is indexed along (for elementwise vectorization checks).
    pub const fn indexed_dimensions(
        self,
        rows_dim: Dimension,
    ) -> MatmulOperands<Option<Dimension>> {
        match self {
            Self::Slab {
                slab_dim,
                rows: TiledSlabRows::PerBatch,
                ..
            } => MatmulOperands {
                lhs: None,
                rhs: Some(slab_dim),
                out: None,
            },
            Self::Slab {
                slab_dim,
                rows: TiledSlabRows::Grouped { lhs },
                ..
            } => MatmulOperands {
                lhs: match lhs {
                    TiledGroupedLhs::Runs | TiledGroupedLhs::Gathered => Some(rows_dim),
                },
                rhs: Some(slab_dim),
                out: Some(rows_dim),
            },
            Self::RunOfK => MatmulOperands {
                lhs: Some(K),
                rhs: Some(K),
                out: None,
            },
        }
    }
}

/// Pure, hardware-independent structural extraction of a tiled contraction stage (and optional
/// fused region epilogue) from a [`StagePlan`].
#[derive(Debug, Clone)]
pub struct TiledContractSpecs {
    /// Stated row count (`M`).
    pub stated_rows: usize,
    /// Per-role column count (`N`).
    pub n: usize,
    /// Contraction depth (`K`).
    pub k: usize,
    /// Batch dimensions and their concrete extents.
    pub batches: Vec<(Dimension, usize)>,
    /// Batch product held by each operand (1 when broadcast).
    pub batches_held: MatmulOperands<usize>,
    /// Column roles on the weight (`Single` or `Pairs`).
    pub roles: ColumnRoles,
    /// Optional slab/run indexing structure extracted from operand projections.
    pub index: Option<TiledIndex>,
    /// LHS physical binding specification.
    pub lhs_binding: OperandBindingSpec,
    /// RHS physical binding specification.
    pub rhs_binding: OperandBindingSpec,
    /// Output physical binding specification (for contraction product or fused primary output).
    pub out_binding: OperandBindingSpec,
    /// Optional product binding specification when distinct from `out_binding` (fused epilogue).
    pub prod_binding: Option<OperandBindingSpec>,
    /// Explicit static dimensions compiled into the blueprint partitioning.
    pub static_dims: InlineDims,
    /// Optional trailing fused region epilogue.
    pub epilogue: Option<RegionEpilogueSpec>,
}

impl TiledContractSpecs {
    /// Extracts tiled contraction metadata strictly from `stage`'s graph structure and bindings.
    ///
    /// # Errors
    ///
    /// Returns [`TILED_CONTRACT_UNSUPPORTED`] when `stage` is windowed, lacks a leading `SumProd`
    /// contraction over `K`, lacks required operand bindings, or carries an unsupported epilogue.
    pub fn extract(stage: &StagePlan) -> Result<Self, Decline> {
        let nodes = stage.problem.nodes();
        let Some(first) = nodes.first() else {
            return Err(TILED_CONTRACT_UNSUPPORTED);
        };
        let ElementaryProblem::Contract {
            semiring: Semiring::SumProd,
            dims,
            ..
        } = &first.problem
        else {
            return Err(TILED_CONTRACT_UNSUPPORTED);
        };
        let ([lhs_id, rhs_id], [prod_id]) = (first.inputs.as_slice(), first.outputs.as_slice())
        else {
            return Err(TILED_CONTRACT_UNSUPPORTED);
        };
        if dims.as_slice() != [K] {
            return Err(TILED_CONTRACT_UNSUPPORTED);
        }

        let extractor = StageExtractor::new(stage);
        let lhs = extractor.extract_operand(*lhs_id, "missing lhs contraction operand")?;
        let rhs = extractor.extract_operand(*rhs_id, "missing rhs contraction operand")?;
        let prod = extractor.extract_operand(*prod_id, "missing product contraction operand")?;
        if lhs.spec.projection.is_windowed() || rhs.spec.projection.is_windowed() {
            return Err(TILED_CONTRACT_UNSUPPORTED);
        }

        let epilogue = match nodes.len() > 1 {
            false => {
                if stage.problem.outputs() != [*prod_id] {
                    return Err(TILED_CONTRACT_UNSUPPORTED);
                }
                None
            }
            true => Some(RegionEpilogueExtractor::new(stage).extract(*prod_id)?),
        };
        let out_id = epilogue.map_or(*prod_id, |spec| spec.primary_out_id);
        let out = extractor.extract_operand(out_id, "missing output contraction operand")?;

        let lhs_binding = *lhs.binding_or("missing lhs operand binding")?;
        let rhs_binding = *rhs.binding_or("missing rhs operand binding")?;
        let out_binding = *out.binding_or("missing output operand binding")?;
        let prod_binding = (out_id != *prod_id)
            .then(|| prod.binding.copied())
            .flatten();

        let space = stage.problem.space();
        if !space.contains(M) || !space.contains(N) || !space.contains(K) {
            return Err(TILED_CONTRACT_UNSUPPORTED);
        }
        let stated_rows = space.extent(M);
        let n = space.extent(N);
        let k = space.extent(K);

        let roles = match (rhs.spec.roles, prod.spec.roles) {
            (ColumnRoles::Pairs, _) | (_, ColumnRoles::Pairs) => ColumnRoles::Pairs,
            (ColumnRoles::Single, ColumnRoles::Single) => {
                match space.contains(S) && space.extent(S) == 2 && rhs.spec.dims.contains(&S) {
                    true => ColumnRoles::Pairs,
                    false => ColumnRoles::Single,
                }
            }
        };

        let index = extract_index(
            space,
            &lhs.spec.projection,
            &rhs.spec.projection,
            &out.spec.projection,
            &prod.spec.projection,
        )?;
        let (batches, batches_held) = extract_batches(space, index, &lhs.spec.dims, &rhs.spec.dims);
        let static_dims = merge_static_dims(&[
            lhs_binding.static_dims,
            rhs_binding.static_dims,
            out_binding.static_dims,
        ]);

        Ok(Self {
            stated_rows,
            n,
            k,
            batches,
            batches_held,
            roles,
            index,
            lhs_binding,
            rhs_binding,
            out_binding,
            prod_binding,
            static_dims,
            epilogue,
        })
    }

    /// Checks that no fused region epilogue is attached to this contraction stage.
    ///
    /// # Errors
    ///
    /// Returns [`TILED_CONTRACT_UNSUPPORTED`] when an epilogue is present.
    pub fn check_no_epilogue(&self) -> Result<(), Decline> {
        match self.epilogue {
            None => Ok(()),
            Some(_) => Err(TILED_CONTRACT_UNSUPPORTED),
        }
    }

    /// Resolves hardware-dependent operand packings and destination mode into a
    /// [`TiledContractProblem`].
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] when a packed operand's scheme or tile order cannot be read on
    /// `hw`.
    pub fn resolve(
        &self,
        hw: &Hardware,
        contract: Option<&SinkContract>,
    ) -> Result<TiledContractProblem, Decline> {
        let prod_out_elem = resolve_product_out_elem(
            &self.lhs_binding,
            &self.rhs_binding,
            &self.out_binding,
            self.prod_binding.as_ref(),
        );
        let (lhs_elem, lhs_input, lhs_layout) =
            resolve_input(hw, MatmulOperand::Lhs, &self.lhs_binding, prod_out_elem)?;
        let (rhs_elem, rhs_input, rhs_layout) =
            resolve_input(hw, MatmulOperand::Rhs, &self.rhs_binding, prod_out_elem)?;
        let out_layout = resolve_plain_layout(MatmulOperand::Out, self.out_binding.inner_dim);
        let elements = MatmulOperands {
            lhs: lhs_elem,
            rhs: rhs_elem,
            out: prod_out_elem,
        };
        let inputs = MatmulOperands {
            lhs: lhs_input,
            rhs: rhs_input,
            out: StoredInput::plain(prod_out_elem),
        };
        let layouts = MatmulOperands {
            lhs: lhs_layout,
            rhs: rhs_layout,
            out: out_layout,
        };
        let elem_alignments = MatmulOperands {
            lhs: self.lhs_binding.placement.elem_alignment,
            rhs: self.rhs_binding.placement.elem_alignment,
            out: self.out_binding.placement.elem_alignment,
        };
        let buffer_alignments = MatmulOperands {
            lhs: self
                .lhs_binding
                .buffer_alignment
                .unwrap_or(elem_alignments.lhs),
            rhs: self
                .rhs_binding
                .buffer_alignment
                .unwrap_or(elem_alignments.rhs),
            out: self
                .out_binding
                .buffer_alignment
                .unwrap_or(elem_alignments.out),
        };
        let start_bytes = MatmulOperands {
            lhs: self.lhs_binding.placement.start_bytes,
            rhs: self.rhs_binding.placement.start_bytes,
            out: self.out_binding.placement.start_bytes,
        };
        let out_stored_tile = match self.epilogue.is_some() {
            true => self
                .prod_binding
                .and_then(|binding| binding.stored_tile)
                .map(to_matmul_stored_tile),
            false => self.out_binding.stored_tile.map(to_matmul_stored_tile),
        };
        let stored_tiles = MatmulOperands {
            lhs: self.lhs_binding.stored_tile.map(to_matmul_stored_tile),
            rhs: self.rhs_binding.stored_tile.map(to_matmul_stored_tile),
            out: out_stored_tile,
        };
        let reading = match self.lhs_binding.rounded_tf32 || self.rhs_binding.rounded_tf32 {
            true => MatmulReading::Rounded,
            false => MatmulReading::AsStored,
        };
        let sum_elem = self
            .out_binding
            .accumulator_elem
            .or_else(|| self.prod_binding.and_then(|b| b.accumulator_elem))
            .unwrap_or_else(|| default_sum_elem(elements.lhs));
        let destination =
            match contract.is_some_and(|c| !c.require_region_handoff) && self.epilogue.is_none() {
                true => MatmulDestination::Sink,
                false => MatmulDestination::Buffer,
            };
        Ok(TiledContractProblem {
            batches: self.batches.clone(),
            stated_rows: self.stated_rows,
            n: self.n,
            k: self.k,
            elements,
            sum_elem,
            batches_held: self.batches_held,
            elem_alignments,
            buffer_alignments,
            start_bytes,
            layouts,
            stored_tiles,
            destination,
            inputs,
            index: self.index,
            roles: self.roles,
            reading,
            static_dims: self.static_dims,
            epilogue: self.epilogue,
        })
    }
}

/// Hardware-resolved tiled contraction problem mirroring every contract fact needed by scope
/// preparers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TiledContractProblem {
    /// Batch dimensions and their concrete extents.
    pub batches: Vec<(Dimension, usize)>,
    /// Stated row count (`M`).
    pub stated_rows: usize,
    /// Per-role column count (`N`).
    pub n: usize,
    /// Contraction depth (`K`).
    pub k: usize,
    /// Contraction operand elements (`PACKED_FLOAT_ELEM` for packed inputs).
    pub elements: MatmulOperands<ElemType>,
    /// Accumulation element type.
    pub sum_elem: ElemType,
    /// Held batch product per operand.
    pub batches_held: MatmulOperands<usize>,
    /// Element alignments in stated order.
    pub elem_alignments: MatmulOperands<ElemAlignment>,
    /// Element alignments in buffer order.
    pub buffer_alignments: MatmulOperands<ElemAlignment>,
    /// Byte offsets where each operand view starts.
    pub start_bytes: MatmulOperands<u64>,
    /// Contiguity layout per operand.
    pub layouts: MatmulOperands<MatmulLayout>,
    /// Optional stored-tile metadata per operand.
    pub stored_tiles: MatmulOperands<Option<MatmulStoredTile>>,
    /// Output destination kind (`Buffer` or `Sink`).
    pub destination: MatmulDestination,
    /// Stored input descriptors (plain or packed).
    pub inputs: MatmulOperands<StoredInput>,
    /// Optional slab/run indexing mode.
    pub index: Option<TiledIndex>,
    /// Weight column roles.
    pub roles: ColumnRoles,
    /// Caller-requested input rounding (`AsStored` or `RoundedTf32`).
    pub reading: MatmulReading,
    /// Explicit static dimensions compiled into the blueprint.
    pub static_dims: InlineDims,
    /// Optional trailing fused region epilogue.
    pub epilogue: Option<RegionEpilogueSpec>,
}

impl TiledContractProblem {
    /// Returns each operand's [`Packing`] when packed, or `None` when plain.
    pub fn packings(&self) -> MatmulOperands<Option<Packing>> {
        self.inputs.map(|_, input| input.packing())
    }

    /// Returns whether any input operand is packed.
    pub fn is_packed(&self) -> bool {
        self.packings() != MatmulOperands::all(None)
    }

    /// Returns the rhs operand's [`Packing`] when packed.
    pub fn rhs_packing(&self) -> Option<Packing> {
        self.inputs.rhs.packing()
    }

    /// Returns `operand`'s [`Packing`] when packed.
    pub fn input_packing(&self, operand: MatmulOperand) -> Option<Packing> {
        self.inputs.get(operand).packing()
    }

    /// Validates any attached region epilogue against hardware capabilities and problem geometry.
    ///
    /// # Errors
    ///
    /// Propagates [`RegionEpilogueSpec::check_support`] declines.
    pub fn check_epilogue_support(&self, hw: &Hardware) -> Result<(), Decline> {
        match self.epilogue {
            Some(epilogue) => epilogue.check_support(
                hw,
                self.stated_rows,
                self.roles.count(),
                self.n,
                self.elements.out,
            ),
            None => Ok(()),
        }
    }

    /// Validates post-prepare box geometry for any attached region epilogue.
    ///
    /// # Errors
    ///
    /// Propagates [`RegionEpilogueSpec::check_prepared`] declines.
    pub fn check_epilogue_prepared(
        &self,
        box_col_count: usize,
        grid: &Grid,
    ) -> Result<(), Decline> {
        match self.epilogue {
            Some(epilogue) => epilogue.check_prepared(box_col_count, grid),
            None => Ok(()),
        }
    }

    /// Returns region output alignment, start offset, and extra cube shared memory reserved by an
    /// attached region epilogue (or the output buffer's alignment/offset when none is attached).
    pub const fn region_requirements(&self) -> (ElemAlignment, u64, usize) {
        match self.epilogue {
            Some(epilogue) => epilogue.region_requirements(),
            None => (self.elem_alignments.out, self.start_bytes.out, 0),
        }
    }

    /// Whether an external served sink can consume this problem's output (always `true` without an
    /// epilogue, or as [`RegionEpilogueSpec::supports_served_sink`] states).
    pub const fn epilogue_supports_sink(&self) -> bool {
        match self.epilogue {
            Some(epilogue) => epilogue.supports_served_sink(),
            None => true,
        }
    }

    /// Builds a [`MicrokernelNode::Contract`] wrapping `payload` with any attached epilogue, or
    /// `fallback` when no epilogue is attached.
    pub fn contract_node<T>(
        &self,
        payload: T,
        contract: impl FnOnce(T) -> CubeRegionContractKind,
        fallback: impl FnOnce(T) -> ContractMicrokernel,
        box_row_count: usize,
        box_col_count: usize,
    ) -> MicrokernelNode {
        match self.epilogue {
            Some(epilogue) => MicrokernelNode::Contract(ContractMicrokernel::CubeRegionContract(
                Box::new(CubeRegionContractNode {
                    contract: contract(payload),
                    epilogue: epilogue.build_ir(self.elements.out),
                    box_row_count,
                    box_col_count,
                }),
            )),
            None => MicrokernelNode::Contract(fallback(payload)),
        }
    }

    /// Adjusts a staged contraction estimate for any attached region epilogue.
    pub fn adjust_epilogue_staged_estimate(
        &self,
        staging: &mut CubeStaging,
        box_row_count: usize,
        box_col_count: usize,
    ) {
        if let Some(epilogue) = self.epilogue {
            epilogue.adjust_staged_estimate(
                staging,
                self.region_estimate_shape(box_row_count, box_col_count),
            );
        }
    }

    /// Adjusts a shuffle contraction write estimate for any attached region epilogue.
    pub fn adjust_epilogue_shuffle_estimate(
        &self,
        staging: &mut CubeStaging,
        box_row_count: usize,
        box_col_count: usize,
    ) {
        if let Some(epilogue) = self.epilogue {
            epilogue.adjust_shuffle_write_estimate(
                staging,
                self.region_estimate_shape(box_row_count, box_col_count),
            );
        }
    }

    /// Builds the common [`ContractBindMeta`] fields shared across tiled contraction preparers.
    pub fn base_bind_meta(
        &self,
        statement: &MatmulStatement,
        kernel_elements: [ElemType; 4],
        rows_kind: MatmulRowsKind,
        partitioning: &TiledPartitioning,
    ) -> ContractBindMeta {
        ContractBindMeta {
            fill_engine: CopyEngine::Units,
            orders: statement.orders,
            block_scales: MatmulOperands::all(BlockScales::Fields),
            tma_block_scales: statement.block_scales,
            outer_scale: statement.outer_scale,
            planned_space: statement.planned_space,
            decoded_stage: statement.decoded_stage,
            stage: None,
            kernel_elements,
            is_block_scaled: false,
            streaming_rhs: false,
            roles: self.roles,
            rows_kind,
            overhangs_output: partitioning.overhangs_output(),
            box_row_count: partitioning.rows() as usize,
            box_col_count: partitioning.columns() as usize,
            box_k_count: partitioning.k_run() as usize,
            registers_per_unit_count: None,
            ring_held_in_registers: false,
            distributed_batches: partitioning.batch_dimensions().to_vec(),
        }
    }

    /// Builds a default [`StageLaunch`] for `scope`, `partitioning`, `resources`, and `lane_count`.
    pub fn stage_launch(
        &self,
        scope: Scope,
        partitioning: TiledPartitioning,
        resources: CubeResources,
        lane_count: usize,
    ) -> StageLaunch {
        StageLaunch {
            scope,
            partitioning: partitioning.into_tile(),
            resources,
            lane_count,
            output_element_count: self.output_element_count(),
            out_elem_size_bytes: self.elements.out.size(),
            supports_sink: true,
            workspace_layout: None,
        }
    }

    /// Returns the accumulation element type.
    pub const fn sum(&self) -> ElemType {
        self.sum_elem
    }

    /// Returns a clone with packed operands restated to match `planned`, or borrows `self` when
    /// unchanged.
    pub fn read_as(&self, planned: Option<MatmulBlocks>) -> Cow<'_, Self> {
        let Some(planned) = planned else {
            return Cow::Borrowed(self);
        };
        let inputs = self
            .inputs
            .map(|operand, input| match planned.packings.get(operand) {
                Some(packing) => StoredInput {
                    operand: packing.operand,
                    ..input
                },
                None => input,
            });
        match inputs == self.inputs {
            true => Cow::Borrowed(self),
            false => Cow::Owned(Self {
                inputs,
                ..self.clone()
            }),
        }
    }

    /// Checks that every input is plain (unpacked).
    ///
    /// # Errors
    ///
    /// Returns [`MATMUL_PACKED_UNSUPPORTED`] if any input is packed.
    pub fn check_plain(&self) -> Result<(), Decline> {
        match self.is_packed() {
            false => Ok(()),
            true => Err(MATMUL_PACKED_UNSUPPORTED),
        }
    }

    /// Checks that the weight holds a single column role.
    ///
    /// # Errors
    ///
    /// Returns [`MATMUL_ROLES_UNSUPPORTED`] for multi-role weights.
    pub fn check_single_role(&self) -> Result<(), Decline> {
        match self.roles {
            ColumnRoles::Single => Ok(()),
            ColumnRoles::Pairs => Err(MATMUL_ROLES_UNSUPPORTED),
        }
    }

    /// Checks that no table/slab/run indexing is attached.
    ///
    /// # Errors
    ///
    /// Returns [`MATMUL_INDEX_UNREAD`] when `self.index` is `Some`.
    pub fn check_unindexed(&self) -> Result<(), Decline> {
        match self.index {
            None => Ok(()),
            Some(_) => Err(MATMUL_INDEX_UNREAD),
        }
    }

    /// Checks that no packed input carries per-slab-row outer scales into an 8-bit decoded element
    /// that cannot hold them without factoring into the sum.
    ///
    /// # Errors
    ///
    /// Returns [`MATMUL_OUTER_SCALES_UNSUPPORTED`] when an input carries `PerSlabRow` outer scales
    /// and the decoded element is 8-bit.
    pub fn check_outer_scales(&self) -> Result<(), Decline> {
        let kept = OuterScale::Kept.read_in(self.decoded_element()) == OuterScale::Kept;
        match self.has_slab_row_scales() && !kept {
            true => Err(MATMUL_OUTER_SCALES_UNSUPPORTED),
            false => Ok(()),
        }
    }

    /// Returns the float element packed inputs decode into: the float input's element when one
    /// input is plain, or the output element when both inputs are packed.
    pub fn decoded_element(&self) -> ElemType {
        [MatmulOperand::Lhs, MatmulOperand::Rhs]
            .into_iter()
            .find(|&input| self.inputs.get(input).packing().is_none())
            .map_or(self.elements.out, |input| self.elements.get(input))
    }

    /// Whether any packed input carries per-slab-row outer scales.
    pub fn has_slab_row_scales(&self) -> bool {
        MatmulOperand::INPUTS
            .into_iter()
            .any(|operand| self.inputs.get(operand).outer_spread == OuterScaleSpread::PerSlabRow)
    }

    /// Resolves how each packed input's block scales are bound for non-TMA launches.
    ///
    /// # Errors
    ///
    /// Returns [`MATMUL_SCALE_WORDS_IN_TILES`] off TMA when `preferred == BlockScales::Words` and
    /// a packed input stores multi-row scales in tiles.
    pub fn block_scales_for(
        &self,
        preferred: BlockScales,
        by_tma: bool,
    ) -> Result<MatmulOperands<BlockScales>, Decline> {
        Ok(MatmulOperands {
            lhs: self.operand_block_scales(MatmulOperand::Lhs, M, preferred, by_tma)?,
            rhs: self.operand_block_scales(MatmulOperand::Rhs, N, preferred, by_tma)?,
            out: BlockScales::Fields,
        })
    }

    /// Returns `operand`'s alignment in `order`.
    pub fn alignment(&self, operand: MatmulOperand, order: BindingOrder) -> ElemAlignment {
        match order {
            BindingOrder::InBufferOrder => self.buffer_alignments.get(operand),
            BindingOrder::Stated => self.elem_alignments.get(operand),
        }
    }

    /// Registers alignment and start-offset vectorization requirements for `operand` under `order`.
    pub fn require_alignment(
        &self,
        operand: MatmulOperand,
        order: BindingOrder,
        vectorization: &mut Vectorization<MatmulOperand>,
    ) {
        vectorization.require(VectorRequirement::Aligned {
            operand,
            alignment: self.alignment(operand, order),
        });
        vectorization.require(VectorRequirement::Aligned {
            operand,
            alignment: ElemAlignment::at_start(
                self.start_bytes.get(operand),
                self.elements.get(operand).size(),
            ),
        });
    }

    /// Registers alignment, start-offset, and indexed-line vectorization requirements for all
    /// operands under `orders`.
    pub fn require_reads(
        &self,
        orders: MatmulOperands<BindingOrder>,
        vectorization: &mut Vectorization<MatmulOperand>,
    ) {
        let indexed = self
            .index
            .map(|idx| idx.indexed_dimensions(self.dimensions().m));
        for operand in MatmulOperand::ALL {
            self.require_alignment(operand, orders.get(operand), vectorization);
            let innermost = MatmulDimensions::MNK.of(orders.innermost(operand));
            if indexed.is_some_and(|dims| dims.get(operand) == Some(innermost)) {
                vectorization.require(VectorRequirement::Elementwise { operand });
            }
        }
    }

    /// Returns the buffer alignment, start-offset, and stored-tile facts under `orders`.
    pub fn buffers(&self, orders: MatmulOperands<BindingOrder>) -> MatmulBuffers {
        MatmulBuffers {
            alignments: orders.map(|operand, order| self.alignment(operand, order)),
            start_bytes: self.start_bytes,
            stored_tiles: self.stored_tiles,
        }
    }

    /// Whether `operand` in `order` has multi-row 1-element-wide rows (rejected by TMA).
    pub fn rows_one_element_wide(&self, operand: MatmulOperand, order: BindingOrder) -> bool {
        let [rows, columns] = match operand {
            MatmulOperand::Lhs => [self.stated_rows, self.k],
            MatmulOperand::Rhs => [self.k, self.n],
            MatmulOperand::Out => [self.stated_rows, self.n],
        };
        let one_wide = |r: usize, c: usize| c == 1 && r > 1;
        match (order, self.layouts.get(operand)) {
            (BindingOrder::InBufferOrder, MatmulLayout::Col) => {
                one_wide(rows, columns) || one_wide(columns, rows)
            }
            _ => one_wide(rows, columns),
        }
    }

    /// Returns the dimensions this product is stated over (`MNK` or `INSIDE_BLOCKS`).
    pub fn dimensions(&self) -> MatmulDimensions {
        match self.is_packed() {
            false => MatmulDimensions::MNK,
            true => MatmulDimensions::INSIDE_BLOCKS,
        }
    }

    /// Returns the grouped-rows dimension when `self.index` groups rows.
    pub fn grouped_rows(&self) -> Option<Dimension> {
        self.index
            .and_then(TiledIndex::grouped_lhs)
            .map(|_| self.dimensions().m)
    }

    /// Returns distinct operand byte counts across the launch.
    pub fn operand_bytes(&self) -> MatmulOperands<u64> {
        let values = MatmulOperands {
            lhs: self.stated_rows.saturating_mul(self.k),
            rhs: self.k.saturating_mul(self.n),
            out: self.stated_rows.saturating_mul(self.n),
        };
        values.map(|operand, count| {
            let held = self.inputs.get(operand).bytes(count);
            self.batches_held.get(operand).saturating_mul(held) as u64
        })
    }

    /// Returns total logical output element count (`batches_held.out * stated_rows * n`).
    pub fn output_element_count(&self) -> usize {
        self.batches_held
            .out
            .saturating_mul(self.stated_rows)
            .saturating_mul(self.n)
    }

    /// Returns the slice of static dimensions to compile into the blueprint partitioning.
    pub fn compiled_dims(&self, blocks: Option<&MatmulBlocks>) -> Vec<Dimension> {
        let mut dims: Vec<Dimension> = self.static_dims.as_slice().to_vec();
        if let Some(blocks) = blocks {
            for dim in blocks.scaled_dimensions() {
                if !dims.contains(&dim) {
                    dims.push(dim);
                }
            }
        }
        dims
    }

    /// Resolves float operand vector widths for `microkernel` placed by `partitioning`.
    pub fn resolve_float_widths<MK: MatmulMicrokernel>(
        &self,
        hw: &Hardware,
        microkernel: &MK,
        partitioning: &TiledPartitioning,
        mut vectorization: Vectorization<MatmulOperand>,
    ) -> MatmulOperands<usize> {
        let orders = microkernel.statement().orders;
        self.require_reads(orders, &mut vectorization);
        for operand in MatmulOperand::ALL {
            let innermost = MatmulDimensions::MNK.of(orders.innermost(operand));
            partitioning.require_masked_if_overhanging(&mut vectorization, operand, innermost);
        }
        orders.map(|operand, _| {
            vectorization.width(operand, |op| hw.vector_ceiling(self.elements.get(op)))
        })
    }

    /// Resolves packed operand vector widths for a packed rhs `rhs` placed by `partitioning`.
    pub fn resolve_packed_widths(
        &self,
        hw: &Hardware,
        rhs: &Packing,
        partitioning: &TiledPartitioning,
    ) -> MatmulOperands<usize> {
        let operand = &rhs.operand;
        let lined = operand.lined();
        let along = |dimension| match lined == dimension {
            true => operand.read(dimension),
            false => 1,
        };
        let lhs_width = match self.input_packing(MatmulOperand::Lhs) {
            Some(lhs_packing) if lhs_packing.operand.tile_order().is_none() => {
                let block_limit = lhs_packing.operand.scale(K).unwrap_or(along(K));
                along(K).min(block_limit)
            }
            Some(_) => along(K),
            None => {
                let mut vec = Vectorization::new();
                self.require_alignment(MatmulOperand::Lhs, BindingOrder::Stated, &mut vec);
                let block_limit = operand.scale(K).unwrap_or(along(K));
                let ceiling = along(K)
                    .min(block_limit)
                    .min(hw.vector_ceiling(self.elements.lhs));
                vec.width(MatmulOperand::Lhs, |_| ceiling)
            }
        };
        let out_width = {
            let mut vec = Vectorization::new();
            self.require_alignment(MatmulOperand::Out, BindingOrder::Stated, &mut vec);
            partitioning.require_masked_if_overhanging(&mut vec, MatmulOperand::Out, NI);
            let ceiling = along(N).min(hw.vector_ceiling(self.elements.out));
            vec.width(MatmulOperand::Out, |_| ceiling)
        };
        MatmulOperands {
            lhs: lhs_width,
            rhs: operand.read_values(),
            out: out_width,
        }
    }
}

impl TiledContractProblem {
    fn region_estimate_shape(
        &self,
        box_row_count: usize,
        box_col_count: usize,
    ) -> RegionEstimateShape {
        RegionEstimateShape {
            roles: self.roles.count(),
            box_row_count: box_row_count as u64,
            box_col_count,
            out_batches_held: self.batches_held.out,
            stated_rows: self.stated_rows,
            n_role: self.n,
            out_elem: self.elements.out,
        }
    }
    fn operand_block_scales(
        &self,
        which: MatmulOperand,
        across: Dimension,
        preferred: BlockScales,
        by_tma: bool,
    ) -> Result<BlockScales, Decline> {
        let operand = self.inputs.get(which).operand;
        let tiled = operand.tile_order().is_some_and(TileOrder::scales_in_tiles);
        match (preferred, by_tma, tiled, operand.scale_read(across) > 1) {
            (BlockScales::Fields, _, _, _) => Ok(BlockScales::Fields),
            (BlockScales::Words, true, _, _) => Ok(BlockScales::Fields),
            (BlockScales::Words, false, true, true) => Err(MATMUL_SCALE_WORDS_IN_TILES),
            (BlockScales::Words, false, true, false) => Ok(BlockScales::Fields),
            (BlockScales::Words, false, false, _) => Ok(BlockScales::Words),
        }
    }
}

/// Read-only view of a [`TiledContractProblem`] under a [`MatmulRowsKind`].
#[derive(Debug, Clone, Copy)]
pub struct TiledView<'a> {
    problem: &'a TiledContractProblem,
    rows_kind: MatmulRowsKind,
}

impl<'a> TiledView<'a> {
    /// Creates a view over `problem` under `rows_kind`, enforcing cross-operand block agreement,
    /// grouped-rows buffer exclusivity, and whole-rows layout/batch constraints.
    ///
    /// # Errors
    ///
    /// Returns [`MATMUL_PACKED_BLOCKS_DISAGREE`], [`MATMUL_GROUPED_ROWS_BUFFER_ONLY`],
    /// [`MATMUL_WHOLE_ROWS_RHS_LAYOUT_UNSUPPORTED`], [`MATMUL_WHOLE_ROWS_WEIGHT_PER_BATCH`], or
    /// [`MATMUL_WHOLE_ROWS_BATCHES_UNMERGED`] when invariants are violated.
    pub fn new(
        problem: &'a TiledContractProblem,
        rows_kind: MatmulRowsKind,
    ) -> Result<Self, Decline> {
        if let MatmulOperands {
            lhs: Some(lhs),
            rhs: Some(rhs),
            ..
        } = problem.packings()
            && let (Some(lhs_g), Some(rhs_g)) = (
                lhs.operand.grouping(K, problem.k),
                rhs.operand.grouping(K, problem.k),
            )
            && lhs_g != rhs_g
        {
            return Err(MATMUL_PACKED_BLOCKS_DISAGREE);
        }
        if problem.grouped_rows().is_some() && problem.destination != MatmulDestination::Buffer {
            return Err(MATMUL_GROUPED_ROWS_BUFFER_ONLY);
        }
        if rows_kind == MatmulRowsKind::Whole {
            if problem.layouts.rhs == MatmulLayout::Strided {
                return Err(MATMUL_WHOLE_ROWS_RHS_LAYOUT_UNSUPPORTED);
            }
            if problem.batches_held.rhs > 1 {
                return Err(MATMUL_WHOLE_ROWS_WEIGHT_PER_BATCH);
            }
            let batches: usize = problem.batches.iter().map(|&(_, ext)| ext).product();
            let merges = problem.batches_held.lhs == batches && problem.batches_held.out == batches;
            if problem.index.is_none() && !merges {
                return Err(MATMUL_WHOLE_ROWS_BATCHES_UNMERGED);
            }
        }
        Ok(Self { problem, rows_kind })
    }

    /// Returns the row count held by a work item.
    pub fn rows(&self) -> usize {
        self.read_rows().0
    }

    /// Returns the block-split specification when any operand is packed.
    pub fn blocks(&self) -> Option<MatmulBlocks> {
        self.problem.is_packed().then(|| MatmulBlocks {
            packings: self.problem.packings(),
            m: self.rows(),
            n: self.problem.n,
            k: self.problem.k,
        })
    }

    /// Builds the [`MatmulWorkItem`] handed to matmul microkernels.
    pub fn work_item(&self) -> MatmulWorkItem {
        let (_, work_item_rows) = self.read_rows();
        let reading = match self.problem.index.is_some() {
            true => MatmulReading::AsStored,
            false => self.problem.reading,
        };
        MatmulWorkItem {
            reading,
            elements: self.problem.elements,
            sum: self.problem.sum(),
            layouts: self.problem.layouts,
            dimensions: self.problem.dimensions(),
            blocks: self.blocks(),
            rows: work_item_rows,
            destination: self.problem.destination,
            sources: MatmulOperands::all(OperandSource::Direct),
        }
    }

    /// Checks that packed operand reads divide the product cleanly on `hw`.
    ///
    /// # Errors
    ///
    /// Propagates packed-read closure declines from `MatmulOperands::check_reads`.
    pub fn check_reads(&self, hw: &Hardware) -> Result<(), Decline> {
        let operands = self.problem.inputs.map(|_, input| input.operand);
        if operands == MatmulOperands::all(Operand::plain()) {
            return Ok(());
        }
        operands.check_reads(hw, &self.problem.elements, self.problem.n, self.problem.k)
    }

    /// Builds the concrete coordinate [`Space`] partitioned by this view.
    pub fn space(&self) -> Space {
        let extents = [(M, self.rows()), (N, self.problem.n), (K, self.problem.k)];
        let roles = self.problem.roles.count();
        let product: Vec<(Dimension, usize)> = [M, N, K]
            .into_iter()
            .zip(extents)
            .flat_map(|(dimension, extent)| {
                let stated = match self.blocks() {
                    None => vec![extent],
                    Some(blocks) => blocks.dimensions(dimension).to_vec(),
                };
                let role_dim = (dimension == N && roles > 1).then_some((S, roles));
                role_dim.into_iter().chain(stated)
            })
            .collect();
        let indexed = self.problem.index.and_then(TiledIndex::dimension);
        Space::new(
            &[
                self.distributed_batches(),
                product,
                indexed.into_iter().collect(),
            ]
            .concat(),
        )
    }

    /// Returns the batch dimensions distributed over cubes/planes.
    pub fn distributed_batch_dimensions(&self) -> Vec<Dimension> {
        self.distributed_batches()
            .into_iter()
            .map(|(dim, _)| dim)
            .collect()
    }

    /// Partitions the view with `inside` a cube's box, cubes cutting `dimensions` in `order`.
    pub fn partitioning(
        &self,
        inside: Levels,
        dimensions: &[Dimension],
        order: CubeOrder,
    ) -> TiledPartitioning {
        let uncut = self.uncut(dimensions);
        let distributed_batch_dimensions = self.distributed_batch_dimensions();
        let levels = inside
            .cubes(&uncut)
            .ordered(order)
            .batches(&distributed_batch_dimensions)
            .build();
        let partitioning = Partitioning::new(self.space(), levels);
        let cube = self.one_slab(partitioning.box_of(ComputeScope::Cube));
        self.with_grouped_rows(TiledPartitioning::new(
            partitioning,
            cube,
            distributed_batch_dimensions,
            self.rows_kind,
        ))
    }

    /// Partitions the view with `cubes` persistent cubes sharing whole boxes along `dimensions`.
    pub fn persistent_partitioning(
        &self,
        inside: Levels,
        dimensions: &[Dimension],
        cubes: core::num::NonZeroUsize,
    ) -> TiledPartitioning {
        let distributed_batch_dimensions = self.distributed_batch_dimensions();
        let levels = inside.cubes(dimensions).shared_by(cubes.get()).build();
        let partitioning = Partitioning::new(self.space(), levels);
        let cube = self.one_slab(partitioning.box_of(ComputeScope::Cube));
        TiledPartitioning::new(
            partitioning,
            cube,
            distributed_batch_dimensions,
            self.rows_kind,
        )
    }

    /// Partitions the view with launch planes cutting `dimensions` in `order`.
    pub fn plane_partitioning(
        &self,
        inside: Levels,
        dimensions: &[Dimension],
        order: PlaneOrder,
    ) -> TiledPartitioning {
        let uncut = self.uncut(dimensions);
        let distributed_batch_dimensions = self.distributed_batch_dimensions();
        let levels = inside
            .launch_planes(
                &[&uncut[..], &distributed_batch_dimensions].concat(),
                order.clone(),
            )
            .build();
        self.with_grouped_rows(TiledPartitioning::of_launch_planes(
            Partitioning::new(self.space(), levels),
            &order,
            distributed_batch_dimensions,
            self.rows_kind,
        ))
    }

    /// Partitions the view with `cubes` cubes sharing every box's `K` walk end-to-end.
    pub fn shared_partitioning(
        &self,
        inside: Levels,
        dimensions: &[Dimension],
        cubes: core::num::NonZeroUsize,
    ) -> TiledPartitioning {
        let distributed_batch_dimensions = self.distributed_batch_dimensions();
        let levels = inside
            .cubes(dimensions)
            .shared_by(cubes.get())
            .batches(&distributed_batch_dimensions)
            .build();
        TiledPartitioning::of_cubes(
            Partitioning::new(self.space(), levels),
            distributed_batch_dimensions,
            self.rows_kind,
        )
    }
}

impl<'a> TiledView<'a> {
    fn read_rows(&self) -> (usize, MatmulRows) {
        let whole = |rows: usize| {
            let held = match rows {
                0 => 0,
                r => r.next_power_of_two(),
            };
            (rows, MatmulRows::Whole(held))
        };
        match (self.rows_kind, self.problem.index) {
            (MatmulRowsKind::Whole, None) => {
                let batch_prod: usize = self.problem.batches.iter().map(|&(_, ext)| ext).product();
                whole(self.problem.stated_rows * batch_prod)
            }
            (MatmulRowsKind::Whole, Some(_)) => whole(self.problem.stated_rows),
            (MatmulRowsKind::Tiled, _) => (self.problem.stated_rows, MatmulRows::Tiled),
        }
    }

    fn distributed_batches(&self) -> Vec<(Dimension, usize)> {
        match (self.rows_kind, self.problem.index) {
            (_, Some(_)) => self.problem.batches.clone(),
            (MatmulRowsKind::Whole, None) => Vec::new(),
            (MatmulRowsKind::Tiled, None) => self
                .problem
                .batches
                .iter()
                .copied()
                .filter(|&(_, ext)| ext > 1)
                .collect(),
        }
    }

    fn uncut(&self, dimensions: &[Dimension]) -> Vec<Dimension> {
        let grouped = self.problem.grouped_rows();
        dimensions
            .iter()
            .copied()
            .filter(|&dim| Some(dim) != grouped)
            .collect()
    }

    fn with_grouped_rows(&self, partitioning: TiledPartitioning) -> TiledPartitioning {
        match self.problem.grouped_rows() {
            Some(rows) => partitioning.with_grouped_rows(rows),
            None => partitioning,
        }
    }

    fn one_slab(&self, tile: Space) -> Space {
        match self.problem.index.and_then(TiledIndex::dimension) {
            Some((stacked, _)) => Space::new(
                &tile
                    .extents()
                    .map(|(dim, ext)| (dim, if dim == stacked { 1 } else { ext }))
                    .collect::<Vec<_>>(),
            ),
            None => tile,
        }
    }
}

/// Partitioning wrapper for tiled contractions carrying cube-box space, batch dimensions, rows kind,
/// and grouped-rows metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TiledPartitioning {
    partitioning: Partitioning,
    cube: Space,
    batch_dimensions: Vec<Dimension>,
    rows_kind: MatmulRowsKind,
    dimensions_kind: MatmulDimensionsKind,
    grouped: Option<Dimension>,
}

impl TiledPartitioning {
    /// Creates a [`TiledPartitioning`] over `partitioning` and its cube box `cube`.
    pub fn new(
        partitioning: Partitioning,
        cube: Space,
        batch_dimensions: Vec<Dimension>,
        rows_kind: MatmulRowsKind,
    ) -> Self {
        let dimensions_kind = MatmulDimensionsKind::from_space(partitioning.space());
        Self {
            partitioning,
            cube,
            batch_dimensions,
            rows_kind,
            dimensions_kind,
            grouped: None,
        }
    }

    /// Marks `rows` as a grouped-rows dimension not cut by any level.
    pub fn with_grouped_rows(mut self, rows: Dimension) -> Self {
        self.grouped = Some(rows);
        self
    }

    /// Creates a [`TiledPartitioning`] whose cube box is `partitioning.box_of(ComputeScope::Cube)`.
    pub fn of_cubes(
        partitioning: Partitioning,
        batch_dimensions: Vec<Dimension>,
        rows_kind: MatmulRowsKind,
    ) -> Self {
        let cube = partitioning.box_of(ComputeScope::Cube);
        Self::new(partitioning, cube, batch_dimensions, rows_kind)
    }

    /// Creates a [`TiledPartitioning`] whose outermost level spans launch planes in `order`.
    pub fn of_launch_planes(
        partitioning: Partitioning,
        order: &PlaneOrder,
        batch_dimensions: Vec<Dimension>,
        rows_kind: MatmulRowsKind,
    ) -> Self {
        let plane = partitioning.box_of(ComputeScope::Plane);
        let cube = Space::new(
            &plane
                .extents()
                .map(|(dim, ext)| (dim, ext * order.block_along(dim)))
                .collect::<Vec<_>>(),
        );
        Self::new(partitioning, cube, batch_dimensions, rows_kind)
    }

    /// Returns the underlying tile [`Partitioning`].
    pub fn as_tile(&self) -> &Partitioning {
        &self.partitioning
    }

    /// Consumes `self` and returns the underlying concrete tile [`Partitioning`].
    pub fn into_tile(self) -> Partitioning {
        self.partitioning
    }

    /// Returns the concrete problem [`Space`].
    pub fn space(&self) -> &Space {
        self.partitioning.space()
    }

    /// Returns the innermost leaf box.
    pub fn leaf(&self) -> Space {
        self.partitioning.leaf()
    }

    /// Returns the rows kind (`Tiled` or `Whole`).
    pub const fn rows_kind(&self) -> MatmulRowsKind {
        self.rows_kind
    }

    /// Returns the dimensions kind (`Plain` or `BlockSplit`).
    pub const fn dimensions_kind(&self) -> MatmulDimensionsKind {
        self.dimensions_kind
    }

    /// Returns the distributed batch dimensions.
    pub fn batch_dimensions(&self) -> &[Dimension] {
        &self.batch_dimensions
    }

    /// Returns the [`MatmulCubeSpace`] covered by one cube.
    pub fn cube_space(&self) -> MatmulCubeSpace {
        MatmulCubeSpace {
            space: self.cube.clone(),
            leaf: self.leaf(),
            dimensions_kind: self.dimensions_kind,
            overhangs_output: self.overhangs_output(),
            batched: !self.batch_dimensions.is_empty(),
        }
    }

    /// Returns the output rows covered by one cube.
    pub fn rows(&self) -> u64 {
        self.cube_extent(M, MB, MI)
    }

    /// Returns the output columns covered by one cube (one role's columns).
    pub fn columns(&self) -> u64 {
        self.cube_extent(N, NB, NI)
    }

    /// Returns the contraction run along `K` covered by one cube.
    pub fn k_run(&self) -> u64 {
        self.cube_extent(K, KB, KI)
    }

    /// Returns output cells covered by one cube (`rows * columns`).
    pub fn cells(&self) -> usize {
        (self.rows() * self.columns()) as usize
    }

    /// Returns the `(boxes_m, boxes_n)` box counts per batch.
    pub fn cubes(&self) -> (usize, usize) {
        let space = self.partitioning.space();
        let boxes = |dims: &[Dimension]| -> usize {
            dims.iter()
                .map(|&d| space.extent(d).div_ceil(self.cube.extent(d)))
                .product()
        };
        match self.dimensions_kind {
            MatmulDimensionsKind::Plain => (boxes(&[M]), boxes(&[N])),
            MatmulDimensionsKind::BlockSplit => (boxes(&[MB, MI]), boxes(&[NB, NI])),
        }
    }

    /// Returns the cube traversal order.
    pub fn cube_order(&self) -> CubeOrder {
        match self.partitioning.levels()[0].plane_order() {
            Some(order) => order.block_order(),
            None => self
                .partitioning
                .level_distributed(ComputeScope::Cube)
                .map_or(CubeOrder::RowMajor, Level::order),
        }
    }

    /// Returns the [`MatmulStage`] of the first `K`-walking level inside the cubes.
    pub fn stage(&self) -> MatmulStage {
        let mut enclosing = match self.partitioning.levels()[0].plane_order() {
            Some(_) => self.partitioning.box_of(ComputeScope::Plane),
            None => self.cube.clone(),
        };
        for level in &self.partitioning.levels()[1..] {
            let tile = level.child(&enclosing);
            if level.coverage() == Coverage::Walk
                && level.tile(self.dimensions_kind.walked()).is_some()
            {
                return MatmulStage::new(tile, self.dimensions_kind.stage_dimensions());
            }
            enclosing = tile;
        }
        panic!("the partitioning walks no `K` inside its cubes")
    }

    /// Whether the partitioning overhangs `dimension`.
    pub fn overhangs(&self, dimension: Dimension) -> bool {
        self.partitioning.overhangs(dimension)
    }

    /// Adds a masked vectorization requirement for `operand` along `dimension` when this
    /// partitioning overhangs `dimension`.
    pub fn require_masked_if_overhanging(
        &self,
        vectorization: &mut Vectorization<MatmulOperand>,
        operand: MatmulOperand,
        dimension: Dimension,
    ) {
        if self.overhangs(dimension) {
            vectorization.require(VectorRequirement::masked(operand, self.space(), dimension));
        }
    }

    /// Checks that a block-split walk does not overhang `KB` or `KI`.
    ///
    /// # Errors
    ///
    /// Returns [`MATMUL_PACKED_WALK_PAST_K`] when `has_blocks` and either `KB` or `KI` overhangs.
    pub fn check_packed_walk_k(&self, has_blocks: bool) -> Result<(), Decline> {
        match has_blocks && (self.overhangs(KB) || self.overhangs(KI)) {
            true => Err(MATMUL_PACKED_WALK_PAST_K),
            false => Ok(()),
        }
    }

    /// Builds the compiled [`Partitioning`] for `problem` and `blocks`.
    pub fn compiled_for(
        &self,
        problem: &TiledContractProblem,
        blocks: Option<&MatmulBlocks>,
    ) -> Partitioning {
        self.kernel_compiling(&problem.compiled_dims(blocks))
    }

    /// Whether the partitioning overhangs the output (or groups rows).
    pub fn overhangs_output(&self) -> bool {
        self.grouped.is_some()
            || self
                .dimensions_kind
                .output_dimensions()
                .into_iter()
                .any(|dim| self.overhangs(dim))
    }

    /// Returns the count of tiles distributed across units along `dimension`.
    pub fn distributed(&self, dimension: Dimension) -> Option<usize> {
        self.partitioning.distributed(dimension)
    }

    /// Whether cubes share boxes as one flat index (persistent / Stream-K).
    pub fn shares_boxes(&self) -> bool {
        self.partitioning
            .levels()
            .iter()
            .any(|level| level.shared_by().is_some())
    }

    /// Builds the compiled [`Partitioning`] stored in the blueprint with `compiled` dims kept
    /// static and remaining dims freed according to `rows_kind` and `dimensions_kind`.
    pub fn kernel_compiling(&self, compiled: &[Dimension]) -> Partitioning {
        let dynamic: Vec<Dimension> = match self.dimensions_kind {
            MatmulDimensionsKind::Plain => self
                .batch_dimensions
                .iter()
                .chain(self.rows_kind.dynamic_dimensions())
                .copied()
                .filter(|dim| !compiled.contains(dim) && Some(*dim) != self.grouped)
                .collect(),
            MatmulDimensionsKind::BlockSplit => {
                let rows_free = self.rows_kind.dynamic_dimensions().contains(&M)
                    && self.grouped.is_none()
                    && self.partitioning.space().extent(MB) == 1
                    && !compiled.contains(&MI);
                rows_free.then_some(MI).into_iter().collect()
            }
        };
        Partitioning::new(
            self.compiled_space().with_dynamic(&dynamic),
            self.partitioning.levels().to_vec(),
        )
    }

    /// Checks that grouped rows are boxed whole under row-major cube ordering.
    ///
    /// # Errors
    ///
    /// Returns [`MATMUL_GROUPED_ROWS_SWIZZLED`] or [`MATMUL_BOX_OTHER_THAN_ROW_GROUP`].
    pub fn check_groups_boxed(&self, inside: &Levels) -> Result<(), Decline> {
        let Some(rows) = self.grouped else {
            return Ok(());
        };
        if !matches!(self.cube_order().canonicalize(), CubeOrder::RowMajor) {
            return Err(MATMUL_GROUPED_ROWS_SWIZZLED);
        }
        let held = inside.clone().cubes(&[rows]).build()[0]
            .tile(rows)
            .expect("a level naming the rows tiles them");
        match held == self.space().extent(rows) {
            true => Ok(()),
            false => Err(MATMUL_BOX_OTHER_THAN_ROW_GROUP),
        }
    }

    /// Checks that no storage-tiled packed input overhangs an addressed dimension while matching a
    /// contiguous storage tile window in the compiled partitioning.
    ///
    /// # Errors
    ///
    /// Returns [`MATMUL_STORAGE_TILE_OVERHANGS`] when a bind-time storage-tile overhang would fire.
    pub fn check_storage_tiles(
        &self,
        problem: &TiledContractProblem,
        blocks: Option<&MatmulBlocks>,
        widths: MatmulOperands<usize>,
        block_scales: MatmulOperands<BlockScales>,
        cube_count: &CubeCount,
    ) -> Result<(), Decline> {
        let scaled = blocks.map(MatmulBlocks::scaled_dimensions);
        let scaled_dims = scaled.as_deref().unwrap_or(&[]);
        for which in [MatmulOperand::Lhs, MatmulOperand::Rhs] {
            if self.operand_storage_tile_overhangs(
                problem,
                which,
                scaled_dims,
                widths.get(which),
                block_scales.get(which),
                cube_count,
            ) {
                return Err(MATMUL_STORAGE_TILE_OVERHANGS);
            }
        }
        Ok(())
    }
}

impl TiledPartitioning {
    fn cube_extent(&self, plain: Dimension, block: Dimension, inside: Dimension) -> u64 {
        let extent = match self.dimensions_kind {
            MatmulDimensionsKind::Plain => self.cube.extent(plain),
            MatmulDimensionsKind::BlockSplit => self.cube.extent(block) * self.cube.extent(inside),
        };
        extent as u64
    }

    fn compiled_space(&self) -> Space {
        let space = self.partitioning.space();
        match self.rows_kind {
            MatmulRowsKind::Tiled => space.clone(),
            MatmulRowsKind::Whole => {
                let rows = self.dimensions_kind.rows_dimension();
                let cube_rows = self.cube.extent(rows);
                Space::new(
                    &space
                        .extents()
                        .map(|(dim, ext)| (dim, if dim == rows { cube_rows } else { ext }))
                        .collect::<Vec<_>>(),
                )
            }
        }
    }

    fn dimension_overhangs(&self, dimension: Dimension, cube_count: &CubeCount) -> bool {
        if self.overhangs(dimension) {
            return true;
        }
        let Some(level) = self.partitioning.levels().first() else {
            return false;
        };
        level.tile(dimension).is_some()
            && plane_order_overruns(level, self.partitioning.space(), cube_count)
    }

    fn operand_storage_tile_overhangs(
        &self,
        problem: &TiledContractProblem,
        which: MatmulOperand,
        scaled_dimensions: &[Dimension],
        width: usize,
        block_scale: BlockScales,
        cube_count: &CubeCount,
    ) -> bool {
        let Some(packing) = problem.input_packing(which) else {
            return false;
        };
        let Some(order) = packing.operand.tile_order() else {
            return false;
        };
        let concrete = self.partitioning.space();
        let (across, role_rows, rows, slabs) = match which {
            MatmulOperand::Lhs => {
                let lhs_rows = concrete.extent(MB) * concrete.extent(MI);
                (M, lhs_rows, lhs_rows, None)
            }
            MatmulOperand::Rhs | MatmulOperand::Out => {
                let slabs = match (which, problem.index) {
                    (MatmulOperand::Rhs, Some(TiledIndex::Slab { slabs, .. })) => Some(slabs),
                    _ => None,
                };
                (N, problem.n, problem.n * problem.roles.count(), slabs)
            }
        };
        let row_hangs = self.dimension_overhangs(blocked(across).1, cube_count);
        let kb_hangs = self.dimension_overhangs(KB, cube_count);
        let ki_hangs = self.dimension_overhangs(KI, cube_count);
        let (tile_k, tile_rows) = order.tile();
        if (!row_hangs && !kb_hangs && !ki_hangs)
            || problem.k == 0
            || rows == 0
            || slabs == Some(0)
            || !problem.k.is_multiple_of(tile_k)
            || !role_rows.is_multiple_of(tile_rows)
        {
            return false;
        }
        let total_rows = slabs.unwrap_or(1) * rows;
        let kernel = self.kernel_compiling(scaled_dimensions);
        let by_role = which == MatmulOperand::Rhs
            && problem.roles == ColumnRoles::Pairs
            && concrete.contains(S)
            && order.roles() == ColumnRoles::Pairs;
        let matches_meta = |dims: &[Dimension], raw: Metadata| {
            tiled_metadata(raw, slabs).is_some_and(|meta| {
                level_matches_storage_tile(
                    concrete,
                    kernel.space(),
                    kernel.levels(),
                    &operand_dimensions(slabs.is_some(), dims),
                    &meta,
                )
            })
        };
        let words_per_load = width / packing.scheme.num_quants();
        let values_dims = match by_role {
            true => order.values_dimensions(across),
            false => tile_order::values_dimensions(across).to_vec(),
        };
        if words_per_load > 0
            && matches_meta(
                &values_dims,
                values_read_meta(
                    order,
                    by_role,
                    problem.k,
                    across,
                    total_rows,
                    words_per_load,
                ),
            )
        {
            return true;
        }
        if block_scale != BlockScales::Fields || (!row_hangs && !kb_hangs) {
            return false;
        }
        let rows_a_read = match packing.reads_scales_alone() {
            true => 1,
            false => packing.operand.scale_read(across),
        };
        let Some(raw) =
            scales_read_meta(order, by_role, problem.k, across, total_rows, rows_a_read)
        else {
            return false;
        };
        let scales_dims = match by_role {
            true => order.scales_dimensions(across),
            false => tile_order::scales_dimensions(across).to_vec(),
        };
        matches_meta(&scales_dims, raw)
    }
}

fn extract_batches(
    space: &Space,
    index: Option<TiledIndex>,
    lhs_dims: &[Dimension],
    rhs_dims: &[Dimension],
) -> (Vec<(Dimension, usize)>, MatmulOperands<usize>) {
    let slab_dim = index.and_then(|idx| idx.dimension().map(|(dim, _)| dim));
    let batches: Vec<(Dimension, usize)> = space
        .extents()
        .filter(|&(dim, _)| {
            dim != M && dim != N && dim != K && dim != S && dim != EXPERT && Some(dim) != slab_dim
        })
        .collect();
    let held_for = |op_dims: &[Dimension]| -> usize {
        batches
            .iter()
            .filter(|&&(dim, _)| op_dims.contains(&dim))
            .map(|&(_, extent)| extent)
            .product()
    };
    let total_batches: usize = batches.iter().map(|&(_, extent)| extent).product();
    let batches_held = MatmulOperands {
        lhs: held_for(lhs_dims),
        rhs: held_for(rhs_dims),
        out: total_batches,
    };
    (batches, batches_held)
}

fn extract_slab_rows(
    lhs_proj: &ProjectionKind,
    out_proj: &ProjectionKind,
    prod_proj: &ProjectionKind,
) -> Result<TiledSlabRows, Decline> {
    let grouped_out = matches!(out_proj, ProjectionKind::RunDelimited { .. })
        || matches!(prod_proj, ProjectionKind::RunDelimited { .. });
    if !grouped_out {
        return Ok(TiledSlabRows::PerBatch);
    }
    match lhs_proj {
        ProjectionKind::Indexed { .. } => Ok(TiledSlabRows::Grouped {
            lhs: TiledGroupedLhs::Gathered,
        }),
        ProjectionKind::RunDelimited { .. } => Ok(TiledSlabRows::Grouped {
            lhs: TiledGroupedLhs::Runs,
        }),
        _ => Err(TILED_CONTRACT_UNSUPPORTED),
    }
}

fn extract_index(
    space: &Space,
    lhs_proj: &ProjectionKind,
    rhs_proj: &ProjectionKind,
    out_proj: &ProjectionKind,
    prod_proj: &ProjectionKind,
) -> Result<Option<TiledIndex>, Decline> {
    match rhs_proj {
        ProjectionKind::Slabbed { slab_dim, .. } if space.contains(*slab_dim) => {
            let rows = extract_slab_rows(lhs_proj, out_proj, prod_proj)?;
            Ok(Some(TiledIndex::Slab {
                slab_dim: *slab_dim,
                slabs: space.extent(*slab_dim),
                rows,
            }))
        }
        ProjectionKind::RunDelimited { run_dim, .. }
            if *run_dim == K
                && matches!(lhs_proj, ProjectionKind::RunDelimited { run_dim: lhs_run, .. } if *lhs_run == K) =>
        {
            Ok(Some(TiledIndex::RunOfK))
        }
        ProjectionKind::Direct
            if *lhs_proj == ProjectionKind::Direct && *out_proj == ProjectionKind::Direct =>
        {
            Ok(None)
        }
        _ => Err(TILED_CONTRACT_UNSUPPORTED),
    }
}

fn resolve_product_out_elem(
    lhs: &OperandBindingSpec,
    rhs: &OperandBindingSpec,
    out: &OperandBindingSpec,
    prod: Option<&OperandBindingSpec>,
) -> ElemType {
    if let Some(prod_spec) = prod {
        return prod_spec.storage_elem;
    }
    if out.scheme.store == QuantStore::Native || out.storage_elem.is_float() {
        return out.storage_elem;
    }
    [lhs, rhs]
        .into_iter()
        .find(|binding| {
            binding.scheme.store == QuantStore::Native && binding.storage_elem.is_float()
        })
        .map_or(ElemType::Float(FloatKind::F16), |binding| {
            binding.storage_elem
        })
}

fn resolve_input(
    hw: &Hardware,
    which: MatmulOperand,
    binding: &OperandBindingSpec,
    fallback_float: ElemType,
) -> Result<(ElemType, StoredInput, MatmulLayout), Decline> {
    if binding.scheme.store == QuantStore::Native {
        let layout = resolve_plain_layout(which, binding.inner_dim);
        return Ok((
            binding.storage_elem,
            StoredInput::plain(binding.storage_elem),
            layout,
        ));
    }
    let (operand_dims, across) = match which {
        MatmulOperand::Lhs => ([M, K], M),
        MatmulOperand::Rhs => ([K, N], N),
        MatmulOperand::Out => ([M, N], N),
    };
    let lined_dim = binding
        .inner_dim
        .or_else(|| Operand::dimension_of(&binding.scheme, operand_dims))
        .unwrap_or(K);
    let base_operand = Operand::of_scheme(&binding.scheme, lined_dim, operand_dims)
        .or_else(|| {
            Operand::of_scheme(
                &binding.scheme,
                lined_dim,
                [operand_dims[1], operand_dims[0]],
            )
        })
        .ok_or(TILED_CONTRACT_UNSUPPORTED)?;
    let operand = match binding.tile_order {
        Some(order) => base_operand
            .in_tile_order(order, across, hw.load_values(PACKED_WORD))
            .ok_or(TILED_CONTRACT_UNSUPPORTED)?,
        None => base_operand,
    };
    let packing = Packing {
        operand,
        scheme: binding.scheme,
    };
    let decoded_elem = match binding.storage_elem.is_float() {
        true => binding.storage_elem,
        false => fallback_float,
    };
    let base_stored = StoredInput::packed(packing, decoded_elem);
    let stored = match binding.outer_scale_spread {
        OuterScaleSpread::Absent => base_stored,
        outer_spread => StoredInput {
            outer_spread,
            ..base_stored
        },
    };
    let layout = MatmulLayout::of_packing(&packing, which);
    Ok((PACKED_FLOAT_ELEM, stored, layout))
}

fn resolve_plain_layout(which: MatmulOperand, inner_dim: Option<Dimension>) -> MatmulLayout {
    match (which, inner_dim) {
        (MatmulOperand::Lhs, Some(K)) => MatmulLayout::Row,
        (MatmulOperand::Lhs, Some(M)) => MatmulLayout::Col,
        (MatmulOperand::Rhs, Some(N)) => MatmulLayout::Row,
        (MatmulOperand::Rhs, Some(K)) => MatmulLayout::Col,
        (MatmulOperand::Out, Some(N)) => MatmulLayout::Row,
        (MatmulOperand::Out, Some(M)) => MatmulLayout::Col,
        _ => MatmulLayout::Strided,
    }
}

fn to_matmul_stored_tile(spec: cubek_std::operand::StoredTileSpec) -> MatmulStoredTile {
    MatmulStoredTile {
        rows: spec.tile_row_count as usize,
        columns: spec.tile_col_count as usize,
    }
}

fn default_sum_elem(lhs_elem: ElemType) -> ElemType {
    match lhs_elem {
        elem @ (ElemType::Int(_) | ElemType::Float(FloatKind::F64)) => elem,
        _ => ElemType::Float(FloatKind::F32),
    }
}

fn merge_static_dims(sources: &[InlineDims]) -> InlineDims {
    let mut buf = [M; 4];
    let mut len = 0usize;
    for source in sources {
        for &dim in source.as_slice() {
            if !buf[..len].contains(&dim) && len < buf.len() {
                buf[len] = dim;
                len += 1;
            }
        }
    }
    InlineDims::from_slice(&buf[..len])
}

fn values_read_meta(
    order: TileOrder,
    by_role: bool,
    k: usize,
    across: Dimension,
    total_rows: usize,
    words_per_load: usize,
) -> Metadata {
    match by_role {
        true => order.kernel_values_read_by_role(k, (across, total_rows), words_per_load),
        false => order.kernel_values_read(k, (across, total_rows), words_per_load),
    }
}

fn scales_read_meta(
    order: TileOrder,
    by_role: bool,
    k: usize,
    across: Dimension,
    total_rows: usize,
    rows_a_read: usize,
) -> Option<Metadata> {
    match by_role {
        true => order.kernel_scales_read_by_role(k, (across, total_rows), rows_a_read),
        false => order.kernel_scales_read(k, (across, total_rows), rows_a_read),
    }
}

fn plane_order_overruns(level: &Level, space: &Space, cube_count: &CubeCount) -> bool {
    let Some(order) = level.plane_order() else {
        return false;
    };
    let CubeCount::Static(x, y, _) = *cube_count else {
        return false;
    };
    let (total_blocks, block_planes) = space
        .extents()
        .filter_map(|(dimension, extent)| {
            level.tile(dimension).map(|tile| (dimension, extent, tile))
        })
        .fold(
            (1usize, 1usize),
            |(blocks, planes), (dimension, extent, tile)| {
                let block = order.block_along(dimension);
                (
                    blocks.saturating_mul(extent.div_ceil(tile).div_ceil(block)),
                    planes.saturating_mul(block),
                )
            },
        );
    (x as usize)
        .saturating_mul(y as usize)
        .saturating_mul(order.planes_per_cube())
        > total_blocks.saturating_mul(block_planes)
}

fn tiled_metadata(whole: Metadata, slabs: Option<usize>) -> Option<Metadata> {
    match slabs {
        Some(count) => TileOrder::stacked(&whole, count),
        None => Some(whole),
    }
}

fn operand_dimensions(stacked: bool, dimensions: &[Dimension]) -> Vec<Dimension> {
    stacked
        .then_some(EXPERT)
        .into_iter()
        .chain(dimensions.iter().copied())
        .collect()
}

fn axis_dimensions(dims: &[Dimension], meta: &Metadata) -> Vec<Dimension> {
    let mut labels = vec![dims[0]; meta.shape.len()];
    for (dimension, physical) in dims
        .iter()
        .copied()
        .zip(meta.tiling.physical_dims(dims.len()))
    {
        for axis in physical {
            labels[axis] = dimension;
        }
    }
    labels
}

fn contiguous_storage_tiles(dims: &[Dimension], meta: &Metadata) -> Vec<Vec<(Dimension, usize)>> {
    if !meta.tiling.is_tiled() || dims.is_empty() {
        return Vec::new();
    }
    let labels = axis_dimensions(dims, meta);
    let mut axes: Vec<(usize, usize, Dimension)> = meta
        .shape
        .iter()
        .copied()
        .zip(meta.strides.iter().copied())
        .zip(labels)
        .filter_map(|((extent, stride), dimension)| {
            (extent > 1).then_some((stride, extent, dimension))
        })
        .collect();
    axes.sort_by_key(|&(stride, extent, _)| (stride, extent));
    let mut tiles = Vec::new();
    let mut current: Vec<(Dimension, usize)> = Vec::new();
    let mut run = 1usize;
    for (stride, extent, dimension) in axes {
        if stride != run {
            break;
        }
        run *= extent;
        let continues = current.last().is_some_and(|&(last, _)| last == dimension);
        match current.iter_mut().find(|(seen, _)| *seen == dimension) {
            Some(_) if !continues => break,
            Some((_, total)) => *total *= extent,
            None => current.push((dimension, extent)),
        }
        tiles.push(current.clone());
    }
    tiles
}

fn tile_extent_for(tile: &[(Dimension, usize)], dimension: Dimension) -> usize {
    tile.iter()
        .find_map(|&(own, size)| (own == dimension).then_some(size))
        .unwrap_or(1)
}

fn window_matches_tile(
    dims: &[Dimension],
    window: &[(usize, bool)],
    tile: &[(Dimension, usize)],
) -> bool {
    dims.iter()
        .zip(window)
        .all(|(&dimension, &(extent, dynamic))| {
            !dynamic && extent == tile_extent_for(tile, dimension)
        })
}

fn level_matches_storage_tile(
    concrete: &Space,
    kernel_space: &Space,
    levels: &[Level],
    dims: &[Dimension],
    meta: &Metadata,
) -> bool {
    let tiles = contiguous_storage_tiles(dims, meta);
    if tiles.is_empty() {
        return false;
    }
    let mut window: Vec<(usize, bool)> = dims
        .iter()
        .map(|&dimension| {
            (
                concrete.extent(dimension),
                kernel_space.is_dynamic(dimension),
            )
        })
        .collect();
    for level in levels {
        for (&dimension, cut) in dims.iter().zip(window.iter_mut()) {
            if let Some(tile) = level.tile(dimension) {
                *cut = (tile, false);
            }
        }
        if tiles
            .iter()
            .any(|tile| window_matches_tile(dims, &window, tile))
        {
            return true;
        }
    }
    false
}
