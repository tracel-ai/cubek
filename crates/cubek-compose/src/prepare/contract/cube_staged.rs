//! Cube-scope staged tiled contraction preparer ([`CubeStagedContractPreparer`]) covering
//! fragments, TMA-stored, region-handoff (with optional fused region epilogue), and WGMMA launches.

use std::borrow::Cow;

use cubecl::cmma::MatrixLayout;
use cubecl::ir::ElemType;
use cubecl::tile::StageStorage;
use cubecl::tile::launch::{
    CopyEngine, Decline, MemoryKind, MoveDestination, MoveFill, MoveSource, TensorMapFacts,
    VectorRequirement, Vectorization,
};
use cubecl::tile::layout::ElemAlignment;
use cubecl::tile::space::{ComputeScope, CubeOrder};
use cubecl::tile::stage::{RowChunks, StagedOperands};
use cubek_microkernel::matmul::cube::{
    CubeStagedBoxDecline, CubeStagedFill, CubeStagedMatmulMicrokernel,
    CubeStagedMatmulMicrokernelSettings, CubeStagedMatmulResolution, CubeStagedNeighbours,
    CubeStagedStore, CubeStagedTmaDecline, CubeStagedTmaStoreDecline, MatmulCubeSpace,
    MatmulCubeWrite,
};
use cubek_microkernel::matmul::{
    MatmulBlocks, MatmulDim, MatmulDimensions, MatmulMicrokernel, MatmulOperand, MatmulOperands,
    MatmulOutputWrite, MatmulRowsKind, MatmulStoredTile, MatmulWorkItem,
};
use cubek_std::layout::stored::{OuterScaleSpread, Packing};
use cubek_std::layout::tile_order::TileOrder;
use cubek_std::layout::{BindingOrder, ColumnRoles};
use cubek_std::matmul_dimensions::{K, KI, N};
use cubek_std::microkernel::{CubeStaging, KernelEstimate, Microkernel};
use cubek_std::routine::{CubeResources, Grid};
use cubek_std::scope::Scope;
use cubek_std::sink::{SinkContract, SinkError};
use cubek_std::{Hardware, TMA_ALIGNMENT_BYTES};

use super::block_scaled::BlockScaledStep;
use super::epilogue::RegionEpilogueExtractor;
use super::specs::{PACKED_WORD, TiledContractProblem, TiledContractSpecs};
use super::tiled_partitioning::TiledPartitioning;
use super::tiled_view::TiledView;
use crate::launch::contract_meta::ContractBindMeta;
use crate::planning::{ContractMicrokernel, CubeRegionContractKind, StagePlan};
use crate::prepare::extract::{StageBlueprintMeta, StageExtractor, StageLaunch};
use crate::prepare::stage::PreparedStage;
use crate::settings::{CubeFillEngineKind, CubeTiledStoreKind};

/// Width of one packed `u32` word in bytes.
const PACKED_WORD_BYTES: usize = size_of::<u32>();

/// Declined when a decoded packed input in a swizzled stage lands narrower than one packed word.
pub const MATMUL_DECODED_LINE_NARROWER_THAN_WORD: Decline = Decline::Unserved {
    why: "a swizzled stage's decoded line holds fewer values than one packed word",
};

/// Declined when TMA fill is requested on an indexed/slabbed/run-delimited contraction.
pub const MATMUL_INDEX_UNREAD_BY_TMA: Decline = Decline::Unserved {
    why: "the TMA engine does not read table-indexed contraction operands",
};

/// Declined when TMA encounters multi-row 1-element-wide rows.
pub const MATMUL_ONE_ELEMENT_ROWS_UNMOVED_BY_TMA: Decline = Decline::Unserved {
    why: "the TMA engine does not move multi-row one-element-wide tensors",
};

/// Declined when the tile engine does not select TMA for a plain input buffer.
pub const MATMUL_TILE_LANDS_NO_TMA_BOX: Decline = Decline::Unserved {
    why: "the tile layer does not select TMA for one of this contraction's input stages",
};

/// Declined when a multi-stage ring carries per-slab-row outer scales.
pub const MATMUL_ROW_SCALES_IN_A_RING: Decline = Decline::Unserved {
    why: "per-slab-row outer scales are not supported in a multi-stage ring",
};

/// Declined when WGMMA settings do not specify a plane-group MMA holder.
pub const MATMUL_WGMMA_REQUIRES_PLANE_GROUP: Decline = Decline::Unserved {
    why: "cube-staged-wgmma requires a plane-group MMA holder",
};

/// Declined when a non-TMA paired-role region launch has untiled block scales.
pub const REGION_SCALES_NOT_IN_TILES: Decline = Decline::Unserved {
    why: "a non-TMA region launch over paired column roles requires block scales stored in tiles",
};

/// Declined when a non-TMA paired-role region launch has per-column outer scales.
pub const REGION_OUTER_SCALES_BY_COLUMN: Decline = Decline::Unserved {
    why: "a non-TMA region launch over paired column roles does not support per-column outer scales",
};

/// Who takes a cube's box out of shared memory when draining whole.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CubeStagedBoxTaker {
    Engine,
    Destination,
}

/// Prepares cube-scope staged tiled contractions (`Staged` and `StagedWgmma`).
pub struct CubeStagedContractPreparer;

impl CubeStagedContractPreparer {
    /// Purely prepares a cube-scope `Staged` tiled contraction `stage` on `hw`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when TMA store is combined with a [`SinkContract`], when an epilogue
    /// requires region handoff, when TMA/block-scaled/shared-memory/storage-tile checks fail, or
    /// when `contract` is violated.
    #[allow(
        clippy::too_many_arguments,
        reason = "forwards unpacked CubeTiledContractSettings::Staged parameters cleanly"
    )]
    pub fn prepare_staged(
        hw: &Hardware,
        stage: &StagePlan,
        specs: &TiledContractSpecs,
        microkernel: &CubeStagedMatmulMicrokernelSettings,
        fill_engine: CubeFillEngineKind,
        filling_planes_count: usize,
        store: CubeTiledStoreKind,
        cube_order: CubeOrder,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        let (_, allows_epilogue, rejects_sink) = store_properties(store);
        if !allows_epilogue {
            specs.check_no_epilogue()?;
        }
        if rejects_sink && contract.is_some() {
            return Err(SinkError::SinkUnsupported.into_decline());
        }
        let problem = specs.resolve(hw, contract)?;
        problem.check_epilogue_support(hw)?;
        let try_fill = |fill| {
            Self::prepare_filled(
                hw,
                stage,
                &problem,
                microkernel,
                cube_order,
                fill,
                store,
                contract,
                include_estimate,
            )
        };
        let explicit_tma = fill_engine == CubeFillEngineKind::Tma || filling_planes_count > 0;
        match store {
            CubeTiledStoreKind::Fragments if explicit_tma => {
                try_fill(tma_fill(filling_planes_count))
            }
            CubeTiledStoreKind::Fragments => Self::prepare_landed_first(hw, microkernel, try_fill),
            CubeTiledStoreKind::Tma => try_fill(tma_fill(filling_planes_count)),
            CubeTiledStoreKind::Region if explicit_tma => {
                prepare_region_tma(hw, filling_planes_count, try_fill)
            }
            CubeTiledStoreKind::Region => prepare_region_auto(hw, try_fill),
        }
    }

    /// Purely prepares a cube-scope `StagedWgmma` tiled contraction `stage` on `hw`.
    ///
    /// # Errors
    ///
    /// Returns [`MATMUL_WGMMA_REQUIRES_PLANE_GROUP`] when `microkernel.plane.holder` is not
    /// [`ComputeScope::MMA_PLANE_GROUP`], or declines when TMA/WGMMA/grid/sink checks fail.
    pub fn prepare_wgmma(
        hw: &Hardware,
        stage: &StagePlan,
        specs: &TiledContractSpecs,
        microkernel: &CubeStagedMatmulMicrokernelSettings,
        cube_order: CubeOrder,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        specs.check_no_epilogue()?;
        if microkernel.plane.holder != ComputeScope::MMA_PLANE_GROUP {
            return Err(MATMUL_WGMMA_REQUIRES_PLANE_GROUP);
        }
        let problem = specs.resolve(hw, contract)?;
        Self::prepare_filled(
            hw,
            stage,
            &problem,
            microkernel,
            cube_order,
            tma_fill(1),
            CubeTiledStoreKind::Fragments,
            contract,
            include_estimate,
        )
    }

    /// Probes shared-memory, cube-grid, and per-unit register counts for a block-scaled
    /// cube-staged candidate without enforcing TMA fill/store buffer-layout checks on synthetic
    /// probe problems.
    pub fn probe_registers(
        hw: &Hardware,
        specs: &TiledContractSpecs,
        microkernel: &CubeStagedMatmulMicrokernelSettings,
        fill_engine: CubeFillEngineKind,
        filling_planes_count: usize,
        store: CubeTiledStoreKind,
    ) -> Option<u32> {
        let problem = specs.resolve(hw, None).ok()?;
        let fill = match (fill_engine, filling_planes_count > 0) {
            (CubeFillEngineKind::Tma, _) | (_, true) => tma_fill(filling_planes_count),
            (CubeFillEngineKind::Auto, false) if hw.bulk_tensor_copy() => CubeStagedFill::BY_TMA,
            (CubeFillEngineKind::Auto, false) => CubeStagedFill::on(hw),
        };
        let (mk_store, _, _) = store_properties(store);
        let (read, picked) = planned_staged(hw, &problem, microkernel, fill, mk_store).ok()?;
        let placed = place_staged(
            hw,
            &read,
            microkernel,
            CubeOrder::RowMajor,
            fill,
            mk_store,
            picked,
            CubeStagedBoxTaker::Destination,
        )
        .ok()?;
        let inside = placed
            .resolved
            .microkernel
            .launch_tiling_in(placed.cube_space.roles());
        let partitioning = placed.view.partitioning(
            inside,
            &[placed.item.dimensions.m, placed.item.dimensions.n],
            CubeOrder::RowMajor,
        );
        let resources = CubeResources {
            plane_width: placed.resolved.plane_width,
            shared_memory: placed.resolved.shared_memory_bytes,
        };
        let grid = Grid::new(hw, partitioning.as_tile(), resources).ok()?;
        Some(
            placed
                .resolved
                .microkernel
                .plane()
                .registers_per_unit(&placed.contracted, grid.planes().width),
        )
    }
    /// Tries TMA stage fill first when `hw` offers bulk tensor copy and `settings` asks for
    /// swizzled default scratch; falls back to `CubeStagedFill::on(hw)` on non-broken declines.
    pub fn prepare_landed_first<P>(
        hw: &Hardware,
        settings: &CubeStagedMatmulMicrokernelSettings,
        prepare: impl Fn(CubeStagedFill) -> Result<P, Decline>,
    ) -> Result<P, Decline> {
        let lands_as_asked = settings.stage_layout == CubeStagedMatmulMicrokernelSettings::SWIZZLED
            && settings.scratch == CubeStagedMatmulMicrokernelSettings::DEFAULT.scratch;
        if hw.bulk_tensor_copy() && lands_as_asked {
            match prepare(CubeStagedFill::BY_TMA) {
                Ok(prepared) => return Ok(prepared),
                Err(decline) if decline.is_broken() => return Err(decline),
                Err(_) => {}
            }
        }
        prepare(CubeStagedFill::on(hw))
    }

    /// Validates decoded packed reads and block-scaled plane steps for `microkernel` over `view`.
    ///
    /// # Errors
    ///
    /// Propagates read-closure declines from [`TiledView::check_reads`] and block-scaled step
    /// declines from [`BlockScaledStep::check_plane`].
    pub fn check_staged_reads(
        hw: &Hardware,
        view: &TiledView<'_>,
        item: &MatmulWorkItem,
        microkernel: &CubeStagedMatmulMicrokernel,
        by_tma: bool,
    ) -> Result<(), Decline> {
        if microkernel.decoded().is_some() {
            view.check_reads(hw)?;
        }
        if !microkernel.plane().instruction().block_scaled() {
            return Ok(());
        }
        BlockScaledStep::check_plane(hw, &item.packings(), microkernel.plane(), by_tma)
    }

    /// Checks TMA fill eligibility when `engine` is [`CopyEngine::Tma`].
    ///
    /// # Errors
    ///
    /// Propagates declines from [`check_tma_fill`](Self::check_tma_fill).
    pub fn check_fill_engine(
        hw: &Hardware,
        engine: CopyEngine,
        problem: &TiledContractProblem,
        contracted: &MatmulWorkItem,
        cube_space: &MatmulCubeSpace,
        microkernel: &CubeStagedMatmulMicrokernel,
    ) -> Result<(), Decline> {
        if engine != CopyEngine::Tma {
            return Ok(());
        }
        Self::check_tma_fill(hw, problem, contracted, cube_space, microkernel)
    }

    /// Checks whether the TMA engine can fill `microkernel`'s stages over `problem` in
    /// `cube_space`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when TMA is unavailable, stages cannot land, operands are indexed, rows
    /// are one element wide, or the tile engine does not pick TMA for plain inputs.
    pub fn check_tma_fill(
        hw: &Hardware,
        problem: &TiledContractProblem,
        contracted: &MatmulWorkItem,
        cube_space: &MatmulCubeSpace,
        microkernel: &CubeStagedMatmulMicrokernel,
    ) -> Result<(), Decline> {
        CopyEngine::Tma.runs_on(&hw.properties)?;
        let orders = microkernel.plane().statement().orders;
        let laid = problem
            .inputs
            .rhs
            .operand
            .tile_order()
            .map_or(ColumnRoles::Single, TileOrder::roles);
        let columns = problem.n * problem.roles.count();
        if let Some(decline) = CubeStagedTmaDecline::new(
            contracted,
            &problem.buffers(orders),
            cube_space,
            microkernel,
            (laid, columns),
        ) {
            return Err(decline.into());
        }
        problem
            .check_unindexed()
            .map_err(|_| MATMUL_INDEX_UNREAD_BY_TMA)?;
        let one_element_rows = MatmulOperand::INPUTS
            .into_iter()
            .any(|operand| problem.rows_one_element_wide(operand, orders.get(operand)));
        if one_element_rows {
            return Err(MATMUL_ONE_ELEMENT_ROWS_UNMOVED_BY_TMA);
        }
        let unlanded = MatmulOperand::INPUTS
            .into_iter()
            .filter(|&operand| plain_binding(problem, contracted, orders, operand))
            .any(|operand| {
                tile_engine(hw, problem, contracted, cube_space, microkernel, operand)
                    != CopyEngine::Tma
            });
        if unlanded {
            return Err(MATMUL_TILE_LANDS_NO_TMA_BOX);
        }
        Ok(())
    }

    /// Checks that every packed input decoded into a stage has a decoded line at least one packed
    /// word wide.
    ///
    /// # Errors
    ///
    /// Returns [`MATMUL_DECODED_LINE_NARROWER_THAN_WORD`] when swizzled storage caps a decoded
    /// line below one packed word.
    pub fn check_decoded_widths(
        microkernel: &CubeStagedMatmulMicrokernel,
        _problem: &TiledContractProblem,
        item: &MatmulWorkItem,
        storage: &StageStorage,
    ) -> Result<(), Decline> {
        let contracted = microkernel.contracted(item);
        let packings = item.packings();
        for operand in MatmulOperand::INPUTS {
            if microkernel.reads().get(operand).staged().is_some()
                && let Some(packing) = packings.get(operand)
            {
                let width = decoded_width(microkernel, storage, contracted.elements.get(operand));
                if width < packing.scheme.num_quants() {
                    return Err(MATMUL_DECODED_LINE_NARROWER_THAN_WORD);
                }
            }
        }
        Ok(())
    }

    /// Settles operand vector widths for a cube-staged or hypercube-staged launch over either
    /// plain float or block-split spaces, applying `out_extra` to output vectorization.
    #[allow(
        clippy::too_many_arguments,
        reason = "shared staged width resolver across plain and block-split spaces"
    )]
    pub fn resolve_staged_widths<
        MK: MatmulMicrokernel + Microkernel<CubeSpace = MatmulCubeSpace>,
    >(
        hw: &Hardware,
        problem: &TiledContractProblem,
        item: &MatmulWorkItem,
        microkernel: &MK,
        cube_microkernel: &CubeStagedMatmulMicrokernel,
        partitioning: &TiledPartitioning,
        storage: &StageStorage,
        lane_run: StagedLaneRun,
        out_extra: impl FnOnce(&mut Vectorization<MatmulOperand>),
    ) -> MatmulOperands<usize> {
        match item.blocks {
            None => resolve_plain_staged_widths(
                hw,
                problem,
                microkernel,
                cube_microkernel,
                partitioning,
                lane_run,
                out_extra,
            ),
            Some(_) => Self::widths_in_blocks(
                hw,
                problem,
                item,
                cube_microkernel,
                partitioning,
                storage,
                out_extra,
            ),
        }
    }

    /// Settles operand vector widths for a cube-staged or hypercube-staged launch over a
    /// block-split space.
    pub fn widths_in_blocks(
        hw: &Hardware,
        problem: &TiledContractProblem,
        item: &MatmulWorkItem,
        microkernel: &CubeStagedMatmulMicrokernel,
        partitioning: &TiledPartitioning,
        storage: &StageStorage,
        out_extra: impl FnOnce(&mut Vectorization<MatmulOperand>),
    ) -> MatmulOperands<usize> {
        let block = partitioning.cube_space().extent(KI);
        let blocks = item
            .blocks
            .expect("a product over a block-split space has blocks");
        let contracted = microkernel.contracted(item);
        let width = |operand: MatmulOperand| match (
            microkernel.reads().get(operand).staged(),
            blocks.packings.get(operand),
        ) {
            (Some(_), Some(packing)) => decoded_load_width(
                decoded_width(microkernel, storage, contracted.elements.get(operand)),
                &packing,
                hw.vector_ceiling(PACKED_WORD),
                problem.start_bytes.get(operand),
                block,
                stage_operand_cells(partitioning, microkernel, operand),
                filling_units(hw, microkernel),
            ),
            (Some(_), None) => {
                decoded_width(microkernel, storage, contracted.elements.get(operand))
            }
            (None, packing) => unstaged_width_in_blocks(
                hw,
                problem,
                &blocks,
                packing,
                microkernel,
                partitioning,
                operand,
                hw.load_values(contracted.elements.get(operand)).min(block),
            ),
        };
        MatmulOperands {
            lhs: width(MatmulOperand::Lhs),
            rhs: width(MatmulOperand::Rhs),
            out: out_width_in_blocks(hw, problem, &blocks, microkernel, partitioning, out_extra),
        }
    }

    /// Validates paired-role constraints for non-TMA region-handoff launches.
    ///
    /// # Errors
    ///
    /// Returns [`REGION_OUTER_SCALES_BY_COLUMN`], [`REGION_SCALES_NOT_IN_TILES`], or
    /// [`CubeStagedTmaDecline::RolesApart`] when paired roles cannot be addressed directly off TMA.
    pub fn check_non_tma_roles(
        roles: ColumnRoles,
        rhs_order: Option<TileOrder>,
        rhs_stored_tile: Option<MatmulStoredTile>,
        rhs_outer: OuterScaleSpread,
    ) -> Result<(), Decline> {
        if roles == ColumnRoles::Single {
            return Ok(());
        }
        if matches!(
            rhs_outer,
            OuterScaleSpread::PerRow | OuterScaleSpread::PerSlabRow
        ) {
            return Err(REGION_OUTER_SCALES_BY_COLUMN);
        }
        if rhs_stored_tile.is_none() {
            return Err(CubeStagedTmaDecline::RolesApart.into());
        }
        match rhs_order {
            Some(order) if order.roles() == roles && order.scales_in_tiles() => Ok(()),
            Some(order) if order.roles() == roles => Err(REGION_SCALES_NOT_IN_TILES),
            _ => Err(CubeStagedTmaDecline::RolesApart.into()),
        }
    }

    /// Computes the region-consumer output vector width admitted by alignment, start offset, cube
    /// role box width, and per-role total column count.
    pub fn region_output_width(
        hw: &Hardware,
        problem: &TiledContractProblem,
        output_alignment: ElemAlignment,
        output_start_bytes: u64,
        box_cols: usize,
    ) -> usize {
        let out = MatmulOperand::Out;
        let element = problem.elements.out;
        let start = ElemAlignment::at_start(output_start_bytes, element.size());
        let mut vectorization = Vectorization::new();
        for alignment in [output_alignment, start] {
            vectorization.require(VectorRequirement::Aligned {
                operand: out,
                alignment,
            });
        }
        vectorization.require(VectorRequirement::Access {
            operand: out,
            elements: box_cols,
        });
        vectorization.require(VectorRequirement::Access {
            operand: out,
            elements: problem.n,
        });
        vectorization.width(out, |_| hw.load_values(element))
    }

    /// Invokes `f` on `estimate`'s staging section when present.
    pub fn with_staging(estimate: &mut KernelEstimate, f: impl FnOnce(&mut CubeStaging)) {
        if let Some(staging) = estimate.staging.as_mut() {
            f(staging);
        }
    }

    /// Stamps launch-wide distinct operand byte totals onto `staging`'s read and write streams.
    pub fn apply_operand_bytes(staging: &mut CubeStaging, totals: MatmulOperands<u64>) {
        for (stream, total) in staging.reads.iter_mut().zip([totals.lhs, totals.rhs]) {
            stream.operand_bytes = Some(total);
        }
        for (stream, total) in staging.writes.iter_mut().zip([totals.out]) {
            stream.operand_bytes = Some(total);
        }
    }

    /// Registers alignment and start-offset vectorization requirements for `operand` under `order`.
    pub fn require_alignment(
        problem: &TiledContractProblem,
        operand: MatmulOperand,
        order: BindingOrder,
        vectorization: &mut Vectorization<MatmulOperand>,
    ) {
        vectorization.require(VectorRequirement::Aligned {
            operand,
            alignment: problem.alignment(operand, order),
        });
        vectorization.require(VectorRequirement::Aligned {
            operand,
            alignment: ElemAlignment::at_start(
                problem.start_bytes.get(operand),
                problem.elements.get(operand).size(),
            ),
        });
    }

    /// Registers alignment, start-offset, and indexed-line vectorization requirements for all
    /// operands of `problem` under `orders`.
    pub fn require_reads(
        problem: &TiledContractProblem,
        orders: MatmulOperands<BindingOrder>,
        vectorization: &mut Vectorization<MatmulOperand>,
    ) {
        for operand in MatmulOperand::ALL {
            Self::require_read(problem, operand, orders, vectorization);
        }
    }

    /// Registers the requirements of [`require_reads`](Self::require_reads) for `operand` alone.
    pub fn require_read(
        problem: &TiledContractProblem,
        operand: MatmulOperand,
        orders: MatmulOperands<BindingOrder>,
        vectorization: &mut Vectorization<MatmulOperand>,
    ) {
        Self::require_alignment(problem, operand, orders.get(operand), vectorization);
        let indexed = problem
            .index
            .map(|idx| idx.indexed_dimensions(problem.dimensions().m));
        let innermost = MatmulDimensions::MNK.of(orders.innermost(operand));
        if indexed.is_some_and(|dims| dims.get(operand) == Some(innermost)) {
            vectorization.require(VectorRequirement::Elementwise { operand });
        }
    }
}

impl CubeStagedContractPreparer {
    #[allow(
        clippy::too_many_arguments,
        reason = "unified staged preparation helper shared by Fragments, Tma, Region, and Wgmma"
    )]
    fn prepare_filled(
        hw: &Hardware,
        stage: &StagePlan,
        problem: &TiledContractProblem,
        settings: &CubeStagedMatmulMicrokernelSettings,
        cube_order: CubeOrder,
        fill: CubeStagedFill,
        store_kind: CubeTiledStoreKind,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        let (mk_store, is_region, is_tma_store) = store_properties(store_kind);
        let taker = match is_region {
            true => CubeStagedBoxTaker::Destination,
            false => CubeStagedBoxTaker::Engine,
        };
        check_staged_roles(problem, is_region, fill.engine)?;
        let (read, picked) = planned_staged(hw, problem, settings, fill, mk_store)?;
        let placed = place_staged(
            hw, &read, settings, cube_order, fill, mk_store, picked, taker,
        )?;
        Self::check_fill_engine(
            hw,
            fill.engine,
            &read,
            &placed.contracted,
            &placed.cube_space,
            &placed.resolved.microkernel,
        )?;

        let (region_align, region_start, extra_smem) = match is_region {
            true => read.region_requirements(),
            false => (ElemAlignment::ONE, 0, 0),
        };
        let microkernel = placed.resolved.microkernel;
        let statement = microkernel.statement();
        let block_scales = read.block_scales_for(
            statement.block_scales,
            statement.fill_engine == CopyEngine::Tma,
        )?;
        let inside = microkernel.launch_tiling_in(placed.cube_space.roles());
        let partitioning = placed.view.partitioning(
            inside.clone(),
            &[placed.item.dimensions.m, placed.item.dimensions.n],
            cube_order,
        );
        partitioning.check_groups_boxed(&inside)?;
        partitioning.check_packed_walk_k(placed.item.blocks.is_some())?;
        let storage = placed.resolved.storage;
        Self::check_decoded_widths(&microkernel, &read, &placed.item, &storage)?;
        let resources = CubeResources {
            plane_width: placed.resolved.plane_width,
            shared_memory: placed
                .resolved
                .shared_memory_bytes
                .saturating_add(extra_smem),
        };
        let grid =
            StageExtractor::grid_for_contract(hw, partitioning.as_tile(), resources, contract)?;
        check_ring_outer_scales(&read, microkernel.pipelining().stage_count())?;
        let widths = resolve_cube_staged_widths(
            hw,
            &read,
            &placed.item,
            &microkernel,
            &partitioning,
            &storage,
            is_region.then_some((region_align, region_start)),
        );
        partitioning.check_storage_tiles(
            &read,
            placed.item.blocks.as_ref(),
            widths,
            block_scales,
            &grid.launch.cube_count,
        )?;
        let box_row_count = partitioning.rows() as usize;
        let box_col_count = partitioning.columns() as usize;
        read.check_epilogue_prepared(box_col_count, &grid)?;

        let compiled = partitioning.compiled_for(&read, placed.item.blocks.as_ref());
        let est_cube_space = partitioning.cube_space();
        let masks_out = microkernel.output_write(read.layouts.out) == MatmulOutputWrite::Masked;
        let stage_box = partitioning.stage();
        let contract_meta = ContractBindMeta {
            fill_engine: statement.fill_engine,
            block_scales,
            stage: Some(stage_box.clone()),
            is_block_scaled: microkernel.plane().instruction().block_scaled(),
            registers_per_unit_count: Some(
                microkernel
                    .plane()
                    .registers_per_unit(&placed.contracted, grid.planes().width),
            ),
            ring_held_in_registers: microkernel.estimated_ring(&placed.item, &stage_box).held,
            ..read.base_bind_meta(
                &statement,
                placed.contracted.kernel_elements(),
                MatmulRowsKind::Tiled,
                &partitioning,
            )
        };
        let node = read.contract_node(
            placed.resolved.walk,
            |walk| CubeRegionContractKind::Staged(Box::new(walk)),
            |walk| ContractMicrokernel::CubeStaged(Box::new(walk)),
            box_row_count,
            box_col_count,
        );
        let launch = StageLaunch {
            supports_sink: !is_tma_store && read.epilogue_supports_sink(),
            ..read.stage_launch(Scope::Cube, partitioning, resources, widths.out)
        };
        let meta = StageBlueprintMeta {
            storage,
            tile_slot_count: microkernel.pipelining().stage_count() as u16,
            masks_out,
            cube_order,
            uses_tma_store: is_tma_store,
            supports_region_handoff: is_region,
            ..StageBlueprintMeta::default()
        };
        read.finalize_prepared(
            hw,
            stage,
            contract,
            include_estimate,
            grid,
            launch,
            widths,
            compiled,
            contract_meta,
            node,
            meta,
            |grid, estimate| {
                microkernel.estimate(&placed.item, &est_cube_space, grid.planes(), estimate);
                Self::with_staging(estimate, |staging| {
                    Self::apply_operand_bytes(staging, read.operand_bytes());
                    RegionEpilogueExtractor::adjust_staged_estimate(
                        read.epilogue.as_ref(),
                        staging,
                        read.region_estimate_shape(box_row_count, box_col_count),
                    );
                });
            },
        )
    }
}

fn prepare_region_tma<P>(
    hw: &Hardware,
    filling_planes_count: usize,
    try_fill: impl Fn(CubeStagedFill) -> Result<P, Decline>,
) -> Result<P, Decline> {
    CopyEngine::Tma.runs_on(&hw.properties)?;
    try_fill(tma_fill(filling_planes_count))
}

fn prepare_region_auto<P>(
    hw: &Hardware,
    try_fill: impl Fn(CubeStagedFill) -> Result<P, Decline>,
) -> Result<P, Decline> {
    if hw.bulk_tensor_copy() {
        match try_fill(CubeStagedFill::BY_TMA) {
            Ok(prepared) => return Ok(prepared),
            Err(Decline::Unserved { .. }) => {}
            Err(decline) => return Err(decline),
        }
    }
    try_fill(CubeStagedFill::on(hw))
}

fn check_ring_outer_scales(
    problem: &TiledContractProblem,
    stage_count: usize,
) -> Result<(), Decline> {
    if stage_count <= 1 {
        return Ok(());
    }
    problem.check_no_slab_row_scales(MATMUL_ROW_SCALES_IN_A_RING)
}

const fn store_properties(store: CubeTiledStoreKind) -> (CubeStagedStore, bool, bool) {
    match store {
        CubeTiledStoreKind::Fragments => (CubeStagedStore::Fragments, false, false),
        CubeTiledStoreKind::Tma => (CubeStagedStore::Tma, false, true),
        CubeTiledStoreKind::Region => (CubeStagedStore::Tma, true, false),
    }
}

fn check_staged_roles(
    problem: &TiledContractProblem,
    is_region: bool,
    fill_engine: CopyEngine,
) -> Result<(), Decline> {
    if !is_region {
        return problem.check_single_role();
    }
    if fill_engine == CopyEngine::Tma {
        return Ok(());
    }
    let rhs_order = problem
        .packings()
        .rhs
        .and_then(|packing| packing.operand.tile_order());
    CubeStagedContractPreparer::check_non_tma_roles(
        problem.roles,
        rhs_order,
        problem.stored_tiles.rhs,
        problem.inputs.rhs.outer_spread,
    )
}

/// Whether [`CubeStagedContractPreparer::resolve_staged_widths`] enforces the plane microkernel's
/// `lane_run` access constraint on plain float inputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StagedLaneRun {
    /// Enforce the plane `lane_run` input vectorization constraint.
    Apply,
    /// Skip the plane `lane_run` input vectorization constraint.
    Skip,
}

fn resolve_plain_staged_widths<MK: MatmulMicrokernel + Microkernel<CubeSpace = MatmulCubeSpace>>(
    hw: &Hardware,
    problem: &TiledContractProblem,
    microkernel: &MK,
    cube_microkernel: &CubeStagedMatmulMicrokernel,
    partitioning: &TiledPartitioning,
    lane_run: StagedLaneRun,
    out_extra: impl FnOnce(&mut Vectorization<MatmulOperand>),
) -> MatmulOperands<usize> {
    let mut vectorization = Vectorization::new();
    microkernel.vectorize(&partitioning.cube_space(), &mut vectorization);
    if lane_run == StagedLaneRun::Apply {
        require_lane_run(hw, cube_microkernel, &mut vectorization);
    }
    out_extra(&mut vectorization);
    problem.resolve_float_widths(hw, microkernel, partitioning, vectorization)
}

fn require_lane_run(
    hw: &Hardware,
    cube_microkernel: &CubeStagedMatmulMicrokernel,
    vectorization: &mut Vectorization<MatmulOperand>,
) {
    let Some(elements) = (cube_microkernel.staged() != StagedOperands::Both
        && cube_microkernel.plane().grid().depth.get() > 1)
        .then(|| cube_microkernel.plane().lane_run(hw))
        .flatten()
    else {
        return;
    };
    for operand in MatmulOperand::INPUTS {
        vectorization.require(VectorRequirement::Access { operand, elements });
    }
}

fn resolve_cube_staged_widths(
    hw: &Hardware,
    read: &TiledContractProblem,
    item: &MatmulWorkItem,
    microkernel: &CubeStagedMatmulMicrokernel,
    partitioning: &TiledPartitioning,
    storage: &StageStorage,
    region_output: Option<(ElemAlignment, u64)>,
) -> MatmulOperands<usize> {
    let mut widths = CubeStagedContractPreparer::resolve_staged_widths(
        hw,
        read,
        item,
        microkernel,
        microkernel,
        partitioning,
        storage,
        StagedLaneRun::Apply,
        |_| {},
    );
    if let Some((region_align, region_start)) = region_output {
        widths.out = CubeStagedContractPreparer::region_output_width(
            hw,
            read,
            region_align,
            region_start,
            partitioning.columns() as usize,
        );
    }
    widths
}

const fn tma_fill(filling_planes: usize) -> CubeStagedFill {
    CubeStagedFill {
        engine: CopyEngine::Tma,
        filling_planes,
    }
}

struct PlacedStaged<'a> {
    view: TiledView<'a>,
    item: MatmulWorkItem,
    contracted: MatmulWorkItem,
    resolved: CubeStagedMatmulResolution,
    cube_space: MatmulCubeSpace,
}

fn planned_staged<'p>(
    hw: &Hardware,
    problem: &'p TiledContractProblem,
    settings: &CubeStagedMatmulMicrokernelSettings,
    fill: CubeStagedFill,
    store: CubeStagedStore,
) -> Result<
    (
        Cow<'p, TiledContractProblem>,
        Option<CubeStagedMatmulMicrokernel>,
    ),
    Decline,
> {
    let item = TiledView::new(problem, MatmulRowsKind::Tiled)?.work_item();
    let microkernel = pick_staged(hw, &item, settings, fill, store)?;
    problem.read_as_or_reuse(
        microkernel.statement().planned_space,
        Some(microkernel),
        |_| Ok(None),
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal staged placement helper"
)]
fn place_staged<'a>(
    hw: &Hardware,
    problem: &'a TiledContractProblem,
    settings: &CubeStagedMatmulMicrokernelSettings,
    cube_order: CubeOrder,
    fill: CubeStagedFill,
    store: CubeStagedStore,
    picked: Option<CubeStagedMatmulMicrokernel>,
    taker: CubeStagedBoxTaker,
) -> Result<PlacedStaged<'a>, Decline> {
    problem.check_outer_scales()?;
    let view = TiledView::new(problem, MatmulRowsKind::Tiled)?;
    let item = view.work_item();
    let microkernel = match picked {
        Some(mk) => mk,
        None => pick_staged(hw, &item, settings, fill, store)?,
    };
    CubeStagedContractPreparer::check_staged_reads(
        hw,
        &view,
        &item,
        &microkernel,
        fill.engine == CopyEngine::Tma,
    )?;
    let contracted = microkernel.contracted(&item);
    if let Some(decline) =
        CubeStagedBoxDecline::of_planes(microkernel.planes(), problem.roles.count())
    {
        return Err(decline.into());
    }
    let inside = microkernel.tiling_in(problem.roles.count());
    let partitioning = view.partitioning(
        inside.clone(),
        &[item.dimensions.m, item.dimensions.n],
        cube_order,
    );
    partitioning.check_groups_boxed(&inside)?;
    let cube_space = partitioning.cube_space();
    match (store, taker) {
        (CubeStagedStore::Fragments, _) => {}
        (CubeStagedStore::Tma, CubeStagedBoxTaker::Engine) => {
            check_tma_store(hw, problem, &contracted, &cube_space, &microkernel)?;
        }
        (CubeStagedStore::Tma, CubeStagedBoxTaker::Destination) => {
            check_box(&cube_space, &microkernel)?;
        }
    }
    let resolved = microkernel.resolve(
        hw,
        &contracted,
        item.packings(),
        &cube_space,
        CubeStagedNeighbours::NONE,
    )?;
    Ok(PlacedStaged {
        view,
        item,
        contracted,
        resolved,
        cube_space,
    })
}

fn pick_staged(
    hw: &Hardware,
    item: &MatmulWorkItem,
    settings: &CubeStagedMatmulMicrokernelSettings,
    fill: CubeStagedFill,
    store: CubeStagedStore,
) -> Result<CubeStagedMatmulMicrokernel, Decline> {
    CubeStagedMatmulMicrokernel::admits(item)?;
    let landed = fill.engine == CopyEngine::Tma;
    CubeStagedMatmulMicrokernel::candidates(hw, item, settings)
        .filter(|candidate| !landed || item.blocks.is_some() || candidate.decoded().is_none())
        .find_map(|candidate| candidate.with_fill(fill).with_store(store).summed(hw, item))
        .ok_or(Decline::Unserved {
            why: CubeStagedMatmulMicrokernel::decline(settings),
        })
}

fn plain_binding(
    problem: &TiledContractProblem,
    contracted: &MatmulWorkItem,
    orders: MatmulOperands<BindingOrder>,
    operand: MatmulOperand,
) -> bool {
    contracted.blocks.is_none() && problem.buffers(orders).stored_tiles.get(operand).is_none()
}

fn tile_engine(
    hw: &Hardware,
    problem: &TiledContractProblem,
    contracted: &MatmulWorkItem,
    cube_space: &MatmulCubeSpace,
    microkernel: &CubeStagedMatmulMicrokernel,
    operand: MatmulOperand,
) -> CopyEngine {
    let orders = microkernel.plane().statement().orders;
    let element = contracted.elements.get(operand);
    let bits = element.size_bits().max(1);
    let buffers = problem.buffers(orders);
    let aligned = buffers
        .alignments
        .get(operand)
        .admits((TMA_ALIGNMENT_BYTES * 8 / bits).max(1));
    let alignment_bytes = match aligned {
        true => TMA_ALIGNMENT_BYTES,
        false => bits.div_ceil(8),
    };
    let stored_tiles = buffers
        .stored_tiles
        .get(operand)
        .map(|tile| vec![(K, tile.columns)])
        .unwrap_or_default();
    let source = MoveSource {
        memory: MemoryKind::Global,
        fill: MoveFill::AsStored,
        line_bits: bits,
        edge: None,
        lies_in_order: true,
        tensor_map: Some(TensorMapFacts {
            batched: cube_space.batched,
            inner_contiguous: true,
            start_alignment_bytes: alignment_bytes,
            row_stride_bytes: alignment_bytes,
            stored_tiles,
        }),
    };
    let destination = MoveDestination {
        memory: MemoryKind::Shared,
        space: microkernel.stage(cube_space).operand_space(operand, orders),
        line_bits: bits,
        element,
    };
    hw.stage_engine(&source, &destination)
}

fn check_tma_store(
    hw: &Hardware,
    problem: &TiledContractProblem,
    contracted: &MatmulWorkItem,
    cube_space: &MatmulCubeSpace,
    microkernel: &CubeStagedMatmulMicrokernel,
) -> Result<(), Decline> {
    let orders = microkernel.plane().statement().orders;
    if let Some(decline) = CubeStagedTmaStoreDecline::new(
        hw,
        contracted,
        &problem.buffers(orders),
        cube_space,
        MatmulCubeWrite::Replace,
        microkernel.planes(),
        microkernel.planes_along_k(),
    ) {
        return Err(decline.into());
    }
    if problem.rows_one_element_wide(MatmulOperand::Out, orders.out) {
        return Err(MATMUL_ONE_ELEMENT_ROWS_UNMOVED_BY_TMA);
    }
    Ok(())
}

fn check_box(
    cube_space: &MatmulCubeSpace,
    microkernel: &CubeStagedMatmulMicrokernel,
) -> Result<(), Decline> {
    CubeStagedBoxDecline::new(
        cube_space,
        MatmulCubeWrite::Replace,
        microkernel.planes(),
        microkernel.planes_along_k(),
    )
    .map_or(Ok(()), |decline| Err(decline.into()))
}

fn out_width_in_blocks(
    hw: &Hardware,
    problem: &TiledContractProblem,
    blocks: &MatmulBlocks,
    microkernel: &CubeStagedMatmulMicrokernel,
    partitioning: &TiledPartitioning,
    extra: impl FnOnce(&mut Vectorization<MatmulOperand>),
) -> usize {
    let operand = MatmulOperand::Out;
    let [_, (inside, inside_extent)] = blocks.dimensions(N);
    let mut vectorization = Vectorization::new();
    for requirement in microkernel.store().vector_requirements() {
        vectorization.require(requirement);
    }
    vectorization.require(VectorRequirement::Access {
        operand,
        elements: microkernel.plane().leaf_extent(MatmulDim::N),
    });
    vectorization.require(VectorRequirement::Access {
        operand,
        elements: inside_extent,
    });
    vectorization.require(
        microkernel
            .plane()
            .cost()
            .line_requirement(operand, MatrixLayout::RowMajor),
    );
    CubeStagedContractPreparer::require_alignment(
        problem,
        operand,
        BindingOrder::Stated,
        &mut vectorization,
    );
    partitioning.require_masked_if_overhanging(&mut vectorization, operand, inside);
    extra(&mut vectorization);
    vectorization.width(operand, |_| hw.vector_ceiling(problem.elements.out))
}

fn float_width_in_blocks(
    problem: &TiledContractProblem,
    blocks: &MatmulBlocks,
    partitioning: &TiledPartitioning,
    operand: MatmulOperand,
    widest: usize,
    decoding_run: Option<usize>,
) -> usize {
    let columns = MatmulOperands {
        lhs: K,
        rhs: N,
        out: N,
    }
    .get(operand);
    let [_, (inside, _)] = blocks.dimensions(columns);
    let mut vectorization = Vectorization::new();
    CubeStagedContractPreparer::require_alignment(
        problem,
        operand,
        BindingOrder::Stated,
        &mut vectorization,
    );
    if let Some(elements) = decoding_run {
        vectorization.require(VectorRequirement::Access { operand, elements });
    }
    partitioning.require_masked_if_overhanging(&mut vectorization, operand, inside);
    vectorization.width(operand, |_| widest)
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal unstaged width resolver in block-split space"
)]
fn unstaged_width_in_blocks(
    hw: &Hardware,
    problem: &TiledContractProblem,
    blocks: &MatmulBlocks,
    packing: Option<Packing>,
    microkernel: &CubeStagedMatmulMicrokernel,
    partitioning: &TiledPartitioning,
    operand: MatmulOperand,
    widest: usize,
) -> usize {
    let decoding_run = microkernel.plane().decoding_run(hw);
    match packing {
        Some(packing) => packed_width_in_blocks(operand, &packing, widest, decoding_run),
        None => float_width_in_blocks(problem, blocks, partitioning, operand, widest, decoding_run),
    }
}

fn packed_width_in_blocks(
    operand: MatmulOperand,
    packing: &Packing,
    widest: usize,
    decoding_run: Option<usize>,
) -> usize {
    let ceiling = packing
        .operand
        .tile_order()
        .map_or(widest, |_| packing.operand.read_values().min(widest));
    let mut vectorization = Vectorization::new();
    if let Some(elements) = decoding_run {
        vectorization.require(VectorRequirement::Access { operand, elements });
    }
    vectorization.width(operand, |_| ceiling)
}

fn stage_operand_cells(
    partitioning: &TiledPartitioning,
    microkernel: &CubeStagedMatmulMicrokernel,
    operand: MatmulOperand,
) -> usize {
    let stage = partitioning.stage();
    let orders = microkernel.plane().statement().orders;
    stage.operand_space(operand, orders).cells() * stage.blocks() * stage.roles_of(operand)
}

fn filling_units(hw: &Hardware, microkernel: &CubeStagedMatmulMicrokernel) -> usize {
    let planes = match microkernel.fill().filling_planes {
        0 => {
            microkernel.planes().count()
                * microkernel.planes_along_k().get()
                * microkernel.plane().instruction().planes()
        }
        fillers => fillers,
    };
    planes * hw.plane_size().unwrap_or(1) as usize
}

fn decoded_width(
    microkernel: &CubeStagedMatmulMicrokernel,
    storage: &StageStorage,
    decoded: ElemType,
) -> usize {
    let step = microkernel.plane().leaf_extent(MatmulDim::K);
    match storage {
        StageStorage::Tiled {
            chunks: RowChunks::Swizzled,
            ..
        } => step.min(RowChunks::CHUNK_BYTES / decoded.size()),
        StageStorage::Tiled { .. } | StageStorage::Strided { .. } | StageStorage::Lines { .. } => {
            step
        }
    }
}

fn decoded_load_width(
    line: usize,
    packing: &Packing,
    max_word_vector: usize,
    start_bytes: u64,
    block: usize,
    stage_cells: usize,
    filling_units: usize,
) -> usize {
    let num_quants = packing.scheme.num_quants();
    let hw_max = max_word_vector.saturating_mul(num_quants);
    let widest = packing.operand.tile_order().map_or(block.min(hw_max), |_| {
        block.min(hw_max).min(packing.operand.read_values())
    });
    let max_words = widest / num_quants;
    if max_words <= 1 {
        return line;
    }
    let mut words = 1usize << max_words.ilog2();
    while words * num_quants > line {
        let width = words * num_quants;
        let align_bytes = words as u64 * PACKED_WORD_BYTES as u64;
        let valid = start_bytes.is_multiple_of(align_bytes)
            && width.is_multiple_of(line)
            && block.is_multiple_of(width)
            && stage_cells.is_multiple_of(width)
            && stage_cells / width >= filling_units;
        if valid {
            return width;
        }
        words /= 2;
    }
    line
}
