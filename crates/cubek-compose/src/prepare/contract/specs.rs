//! Structural extraction of tiled contraction problems, views, partitioning, and shared validation.

use std::borrow::Cow;

use cubecl::ir::{ElemType, FloatKind, UIntKind};
use cubecl::quant::scheme::QuantStore;
use cubecl::tile::launch::{CopyEngine, Decline, Vectorization};
use cubecl::tile::layout::ElemAlignment;
use cubecl::tile::{Dimension, Partitioning, Semiring, Space};
use cubek_microkernel::matmul::{
    MatmulBlocks, MatmulBuffers, MatmulDestination, MatmulDimensions, MatmulLayout,
    MatmulMicrokernel, MatmulOperand, MatmulOperands, MatmulReading, MatmulRowsKind,
    MatmulStatement, MatmulStoredTile, MatmulWorkItem,
};
use cubek_std::Hardware;
use cubek_std::layout::stored::{
    BlockScales, Operand, OuterScale, OuterScaleSpread, Packing, StoredInput,
};
use cubek_std::layout::tile_order::TileOrder;
use cubek_std::layout::{BindingOrder, ColumnRoles};
use cubek_std::matmul_dimensions::{EXPERT, K, M, N, NI, S};
use cubek_std::operand::{InlineDims, OperandBindingSpec, ProjectionKind};
use cubek_std::routine::CubeResources;
use cubek_std::scope::Scope;
use cubek_std::sink::SinkContract;

use super::block_scaled::MATMUL_SCALE_WORDS_IN_TILES;
use super::cube_staged::CubeStagedContractPreparer;
use super::epilogue::{
    REGION_EPILOGUE_UNSUPPORTED, RegionEpilogueExtractor, RegionEpilogueSpec, RegionEstimateShape,
};
use super::tiled_partitioning::TiledPartitioning;
use crate::launch::bind_meta::StageBindMeta;
use crate::launch::contract_meta::ContractBindMeta;
use crate::planning::{
    ContractMicrokernel, ContractProblemRef, CubeRegionContractKind, CubeRegionContractNode,
    MicrokernelNode, StagePlan,
};
use crate::prepare::extract::{ExtractedOperand, StageBlueprintMeta, StageExtractor, StageLaunch};
use crate::prepare::stage::PreparedStage;
use cubek_std::microkernel::KernelEstimate;
use cubek_std::routine::Grid;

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

/// Declined when a routine whose units contract in registers receives grouped rows.
pub const MATMUL_GROUPED_ROWS_UNREAD: Decline = Decline::Unserved {
    why: "grouped rows are not read by contraction routines whose units compute in registers",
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
    /// Batch dimensions and their concrete extents. Arrival Usage.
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
        let Some(ContractProblemRef {
            semiring: Semiring::SumProd,
            dims: [K],
            ..
        }) = first.problem.as_contract()
        else {
            return Err(TILED_CONTRACT_UNSUPPORTED);
        };
        let Some((lhs_id, rhs_id, prod_id)) = first.binary_io() else {
            return Err(TILED_CONTRACT_UNSUPPORTED);
        };

        let extractor = StageExtractor::new(stage);
        let lhs = extractor.extract_operand(lhs_id, "missing lhs contraction operand")?;
        let rhs = extractor.extract_operand(rhs_id, "missing rhs contraction operand")?;
        let prod = extractor.extract_operand(prod_id, "missing product contraction operand")?;
        if lhs.spec.projection.is_windowed() || rhs.spec.projection.is_windowed() {
            return Err(TILED_CONTRACT_UNSUPPORTED);
        }

        let epilogue = extract_optional_epilogue(stage, prod_id)?;
        let out_id = epilogue.map_or(prod_id, |spec| spec.primary_out_id);
        let out = extractor.extract_operand(out_id, "missing output contraction operand")?;

        let lhs_binding = *lhs.binding_or("missing lhs operand binding")?;
        let rhs_binding = *rhs.binding_or("missing rhs operand binding")?;
        let out_binding = *out.binding_or("missing output operand binding")?;
        let prod_binding = (out_id != prod_id).then(|| prod.binding.copied()).flatten();

        let space = stage.problem.space();
        if !space.contains(M) || !space.contains(N) || !space.contains(K) {
            return Err(TILED_CONTRACT_UNSUPPORTED);
        }
        let roles = extract_roles(space, rhs, prod);
        let index = extract_index(space, lhs, rhs, out, prod)?;
        let (batches, batches_held) = extract_batches(space, index, &lhs.spec.dims, &rhs.spec.dims);
        let static_dims = merge_static_dims(&[
            lhs_binding.static_dims,
            rhs_binding.static_dims,
            out_binding.static_dims,
        ]);

        Ok(Self {
            stated_rows: space.extent(M),
            n: space.extent(N),
            k: space.extent(K),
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
        if self.epilogue.is_some() {
            return Err(TILED_CONTRACT_UNSUPPORTED);
        }
        Ok(())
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
        let bindings = MatmulOperands {
            lhs: self.lhs_binding,
            rhs: self.rhs_binding,
            out: self.out_binding,
        };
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
        let elem_alignments = bindings.map(|_, b| b.placement.elem_alignment);
        let buffer_alignments =
            bindings.map(|_, b| b.buffer_alignment.unwrap_or(b.placement.elem_alignment));
        let start_bytes = bindings.map(|_, b| b.placement.start_bytes);
        let out_tile_src = match self.epilogue.is_some() {
            true => self.prod_binding.and_then(|b| b.stored_tile),
            false => self.out_binding.stored_tile,
        };
        let stored_tiles = MatmulOperands {
            lhs: self.lhs_binding.stored_tile.map(to_matmul_stored_tile),
            rhs: self.rhs_binding.stored_tile.map(to_matmul_stored_tile),
            out: out_tile_src.map(to_matmul_stored_tile),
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
    /// Batch dimensions and their concrete extents. Arrival Usage.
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

    /// Returns the rhs operand's [`Packing`] when packed, or `decline` when plain.
    ///
    /// # Errors
    ///
    /// Returns `decline` when the rhs input is plain.
    pub fn require_rhs_packing(&self, decline: Decline) -> Result<Packing, Decline> {
        self.inputs.rhs.packing().ok_or(decline)
    }

    /// Returns the starting view offset of `operand` measured in whole packed `u32` words.
    pub fn start_words(&self, operand: MatmulOperand) -> usize {
        self.start_bytes.get(operand) as usize / PACKED_WORD.size()
    }

    /// Selects `k_run` when `order` binds rhs in buffer order, or `stated_run` in stated order.
    pub const fn rhs_run_for(order: BindingOrder, k_run: usize, stated_run: usize) -> usize {
        match order {
            BindingOrder::InBufferOrder => k_run,
            BindingOrder::Stated => stated_run,
        }
    }

    /// Validates any attached region epilogue against hardware capabilities and problem geometry.
    ///
    /// # Errors
    ///
    /// Returns [`REGION_EPILOGUE_UNSUPPORTED`] for multi-batch contractions with an attached
    /// epilogue, or propagates [`RegionEpilogueSpec::check_support`] declines.
    pub fn check_epilogue_support(&self, hw: &Hardware) -> Result<(), Decline> {
        let Some(epilogue) = self.epilogue else {
            return Ok(());
        };
        if !self.batches.is_empty() && self.batches_held.out > 1 {
            return Err(REGION_EPILOGUE_UNSUPPORTED);
        }
        epilogue.check_support(
            hw,
            self.stated_rows,
            self.roles.count(),
            self.n,
            self.elements.out,
        )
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
        self.epilogue.map_or(Ok(()), |epilogue| {
            epilogue.check_prepared(box_col_count, grid)
        })
    }

    /// Returns region output alignment, start offset, and extra cube shared memory reserved by an
    /// attached region epilogue (or the output buffer's alignment/offset when none is attached).
    pub fn region_requirements(&self) -> (ElemAlignment, u64, usize) {
        self.epilogue.map_or(
            (self.elem_alignments.out, self.start_bytes.out, 0),
            |epilogue| epilogue.region_requirements(),
        )
    }

    /// Whether an external served sink can consume this problem's output (always `true` without an
    /// epilogue, or as [`RegionEpilogueSpec::supports_served_sink`] states).
    pub fn epilogue_supports_sink(&self) -> bool {
        self.epilogue
            .is_none_or(|epilogue| epilogue.supports_served_sink())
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
        let microkernel = match self.epilogue {
            Some(epilogue) => {
                ContractMicrokernel::CubeRegionContract(Box::new(CubeRegionContractNode {
                    contract: contract(payload),
                    epilogue: epilogue.build_ir(self.elements.out),
                    box_row_count,
                    box_col_count,
                }))
            }
            None => fallback(payload),
        };
        MicrokernelNode::Contract(microkernel)
    }

    /// Returns the shape parameters used when adjusting a region-epilogue staging estimate.
    pub fn region_estimate_shape(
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

    /// Builds the common [`ContractBindMeta`] fields for `microkernel` and `item`.
    pub fn item_bind_meta<MK: MatmulMicrokernel>(
        &self,
        microkernel: &MK,
        item: &MatmulWorkItem,
        rows_kind: MatmulRowsKind,
        partitioning: &TiledPartitioning,
    ) -> ContractBindMeta {
        self.base_bind_meta(
            &microkernel.statement(),
            item.kernel_elements(),
            rows_kind,
            partitioning,
        )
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
            lines: statement.lines,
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

    /// Finalizes a prepared contraction grid, populating operand widths, compiled partitioning, and
    /// contraction bind metadata on `meta`.
    ///
    /// # Errors
    ///
    /// Propagates sink validation declines from [`StageExtractor::finalize_prepared_grid`].
    #[allow(
        clippy::too_many_arguments,
        reason = "shared contraction stage finalizer populating widths, compiled partitioning, and bind metadata"
    )]
    pub fn finalize_prepared(
        &self,
        hw: &Hardware,
        stage: &StagePlan,
        contract: Option<&SinkContract>,
        include_estimate: bool,
        grid: Grid,
        launch: StageLaunch,
        widths: MatmulOperands<usize>,
        compiled: Partitioning,
        contract_meta: ContractBindMeta,
        node: MicrokernelNode,
        meta: StageBlueprintMeta,
        estimate_fn: impl FnOnce(&Grid, &mut KernelEstimate),
    ) -> Result<PreparedStage, Decline> {
        let meta = StageBlueprintMeta {
            operand_widths: Some([widths.lhs, widths.rhs, widths.out]),
            compiled_partitioning: Some(compiled),
            bind_meta: Some(Box::new(StageBindMeta::Contract(Box::new(contract_meta)))),
            ..meta
        };
        StageExtractor::new(stage).finalize_prepared_grid(
            hw,
            contract,
            include_estimate,
            grid,
            launch,
            &[],
            node,
            meta,
            estimate_fn,
        )
    }

    /// Returns the accumulation element type.
    pub const fn sum(&self) -> ElemType {
        self.sum_elem
    }

    /// Returns a clone with packed operands and `k` restated to match `planned`, or borrows `self` when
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
        match inputs == self.inputs && planned.k == self.k {
            true => Cow::Borrowed(self),
            false => Cow::Owned(Self {
                inputs,
                k: planned.k,
                ..self.clone()
            }),
        }
    }

    /// Restates `self` under `planned`, reusing `existing` when unchanged or rebuilding via
    /// `rebuild` when restated.
    ///
    /// # Errors
    ///
    /// Propagates declines from `rebuild`.
    pub fn read_as_or_reuse<'p, T>(
        &'p self,
        planned: Option<MatmulBlocks>,
        existing: T,
        rebuild: impl FnOnce(&Self) -> Result<T, Decline>,
    ) -> Result<(Cow<'p, Self>, T), Decline> {
        match self.read_as(planned) {
            Cow::Borrowed(stated) => Ok((Cow::Borrowed(stated), existing)),
            Cow::Owned(restated) => {
                let rebuilt = rebuild(&restated)?;
                Ok((Cow::Owned(restated), rebuilt))
            }
        }
    }

    /// Checks that every input is plain (unpacked).
    ///
    /// # Errors
    ///
    /// Returns [`MATMUL_PACKED_UNSUPPORTED`] if any input is packed.
    pub fn check_plain(&self) -> Result<(), Decline> {
        if self.is_packed() {
            return Err(MATMUL_PACKED_UNSUPPORTED);
        }
        Ok(())
    }

    /// Checks that the weight holds a single column role.
    ///
    /// # Errors
    ///
    /// Returns [`MATMUL_ROLES_UNSUPPORTED`] for multi-role weights.
    pub fn check_single_role(&self) -> Result<(), Decline> {
        if self.roles != ColumnRoles::Single {
            return Err(MATMUL_ROLES_UNSUPPORTED);
        }
        Ok(())
    }

    /// Checks that no table/slab/run indexing is attached.
    ///
    /// # Errors
    ///
    /// Returns [`MATMUL_INDEX_UNREAD`] when `self.index` is `Some`.
    pub fn check_unindexed(&self) -> Result<(), Decline> {
        if self.index.is_some() {
            return Err(MATMUL_INDEX_UNREAD);
        }
        Ok(())
    }

    /// Checks that rows are not grouped into variable-length slab runs.
    ///
    /// # Errors
    ///
    /// Returns [`MATMUL_GROUPED_ROWS_UNREAD`] when rows are grouped.
    pub fn check_ungrouped(&self) -> Result<(), Decline> {
        if self.grouped_rows().is_some() {
            return Err(MATMUL_GROUPED_ROWS_UNREAD);
        }
        Ok(())
    }

    /// Checks that whole-rows layout and batch-merging preconditions hold.
    ///
    /// # Errors
    ///
    /// Returns [`MATMUL_WHOLE_ROWS_RHS_LAYOUT_UNSUPPORTED`], [`MATMUL_WHOLE_ROWS_WEIGHT_PER_BATCH`],
    /// or [`MATMUL_WHOLE_ROWS_BATCHES_UNMERGED`] when whole-rows invariants fail.
    pub fn check_whole_rows(&self) -> Result<(), Decline> {
        if self.layouts.rhs == MatmulLayout::Strided {
            return Err(MATMUL_WHOLE_ROWS_RHS_LAYOUT_UNSUPPORTED);
        }
        if self.batches_held.rhs > 1 {
            return Err(MATMUL_WHOLE_ROWS_WEIGHT_PER_BATCH);
        }
        let batches: usize = self.batches.iter().map(|&(_, ext)| ext).product();
        let merges = self.batches_held.lhs == batches && self.batches_held.out == batches;
        if self.index.is_none() && !merges {
            return Err(MATMUL_WHOLE_ROWS_BATCHES_UNMERGED);
        }
        Ok(())
    }

    /// Checks that no packed input carries per-slab-row outer scales, returning `decline` otherwise.
    ///
    /// # Errors
    ///
    /// Returns `decline` when [`has_slab_row_scales`](Self::has_slab_row_scales) is `true`.
    pub fn check_no_slab_row_scales(&self, decline: Decline) -> Result<(), Decline> {
        if self.has_slab_row_scales() {
            return Err(decline);
        }
        Ok(())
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
        if !kept {
            self.check_no_slab_row_scales(MATMUL_OUTER_SCALES_UNSUPPORTED)?;
        }
        Ok(())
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
        let [rows, columns] = MatmulOperands {
            lhs: [self.stated_rows, self.k],
            rhs: [self.k, self.n],
            out: [self.stated_rows, self.n],
        }
        .get(operand);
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
        for dim in blocks.into_iter().flat_map(MatmulBlocks::scaled_dimensions) {
            if !dims.contains(&dim) {
                dims.push(dim);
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
        CubeStagedContractPreparer::require_reads(self, orders, &mut vectorization);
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
        let lhs_width = match self.inputs.lhs.packing() {
            Some(lhs_packing) if lhs_packing.operand.tile_order().is_none() => {
                let block_limit = lhs_packing.operand.scale(K).unwrap_or(along(K));
                along(K).min(block_limit)
            }
            Some(_) => along(K),
            None => {
                let mut vec = Vectorization::new();
                CubeStagedContractPreparer::require_alignment(
                    self,
                    MatmulOperand::Lhs,
                    BindingOrder::Stated,
                    &mut vec,
                );
                let block_limit = operand.scale(K).unwrap_or(along(K));
                let ceiling = along(K)
                    .min(block_limit)
                    .min(hw.vector_ceiling(self.elements.lhs));
                vec.width(MatmulOperand::Lhs, |_| ceiling)
            }
        };
        let out_width = {
            let mut vec = Vectorization::new();
            CubeStagedContractPreparer::require_alignment(
                self,
                MatmulOperand::Out,
                BindingOrder::Stated,
                &mut vec,
            );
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

fn extract_optional_epilogue(
    stage: &StagePlan,
    prod_id: cubek_std::operand::TensorId,
) -> Result<Option<RegionEpilogueSpec>, Decline> {
    if stage.problem.nodes().len() > 1 {
        return RegionEpilogueExtractor::new(stage)
            .extract(prod_id)
            .map(Some);
    }
    if !stage.problem.has_only_output(prod_id) {
        return Err(TILED_CONTRACT_UNSUPPORTED);
    }
    Ok(None)
}

fn extract_roles(
    space: &Space,
    rhs: ExtractedOperand<'_>,
    prod: ExtractedOperand<'_>,
) -> ColumnRoles {
    let paired = rhs.spec.roles == ColumnRoles::Pairs
        || prod.spec.roles == ColumnRoles::Pairs
        || (space.contains(S) && space.extent(S) == 2 && rhs.spec.dims.contains(&S));
    match paired {
        true => ColumnRoles::Pairs,
        false => ColumnRoles::Single,
    }
}

fn extract_slab_rows(
    lhs: ExtractedOperand<'_>,
    out: ExtractedOperand<'_>,
    prod: ExtractedOperand<'_>,
) -> Result<TiledSlabRows, Decline> {
    if out.run_delimited().is_none() && prod.run_delimited().is_none() {
        return Ok(TiledSlabRows::PerBatch);
    }
    if lhs.run_delimited().is_some() {
        return Ok(TiledSlabRows::Grouped {
            lhs: TiledGroupedLhs::Runs,
        });
    }
    if matches!(lhs.spec.projection, ProjectionKind::Indexed { .. }) {
        return Ok(TiledSlabRows::Grouped {
            lhs: TiledGroupedLhs::Gathered,
        });
    }
    Err(TILED_CONTRACT_UNSUPPORTED)
}

fn extract_index(
    space: &Space,
    lhs: ExtractedOperand<'_>,
    rhs: ExtractedOperand<'_>,
    out: ExtractedOperand<'_>,
    prod: ExtractedOperand<'_>,
) -> Result<Option<TiledIndex>, Decline> {
    if lhs.is_direct_projection() && rhs.is_direct_projection() && out.is_direct_projection() {
        return Ok(None);
    }
    if let (Some((K, _)), Some((K, _))) = (lhs.run_delimited(), rhs.run_delimited()) {
        return Ok(Some(TiledIndex::RunOfK));
    }
    let ProjectionKind::Slabbed { slab_dim, .. } = rhs.spec.projection else {
        return Err(TILED_CONTRACT_UNSUPPORTED);
    };
    if !space.contains(slab_dim) {
        return Err(TILED_CONTRACT_UNSUPPORTED);
    }
    let rows = extract_slab_rows(lhs, out, prod)?;
    Ok(Some(TiledIndex::Slab {
        slab_dim,
        slabs: space.extent(slab_dim),
        rows,
    }))
}

fn is_native_store(binding: &OperandBindingSpec) -> bool {
    binding.scheme.store == QuantStore::Native
}

fn float_storage_elem(binding: &OperandBindingSpec) -> Option<ElemType> {
    binding
        .storage_elem
        .is_float()
        .then_some(binding.storage_elem)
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
    if is_native_store(out) || float_storage_elem(out).is_some() {
        return out.storage_elem;
    }
    [lhs, rhs]
        .into_iter()
        .find_map(|binding| {
            is_native_store(binding)
                .then(|| float_storage_elem(binding))
                .flatten()
        })
        .unwrap_or(ElemType::Float(FloatKind::F16))
}

fn resolve_input(
    hw: &Hardware,
    which: MatmulOperand,
    binding: &OperandBindingSpec,
    fallback_float: ElemType,
) -> Result<(ElemType, StoredInput, MatmulLayout), Decline> {
    if is_native_store(binding) {
        let layout = resolve_plain_layout(which, binding.inner_dim);
        return Ok((
            binding.storage_elem,
            StoredInput::plain(binding.storage_elem),
            layout,
        ));
    }
    let (operand_dims, across) = MatmulOperands {
        lhs: ([M, K], M),
        rhs: ([K, N], N),
        out: ([M, N], N),
    }
    .get(which);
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
    let decoded_elem = float_storage_elem(binding).unwrap_or(fallback_float);
    let stored = StoredInput {
        outer_spread: binding.outer_scale_spread,
        ..StoredInput::packed(packing, decoded_elem)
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
