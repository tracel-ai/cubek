//! Hypercube-scope tiled contraction preparer ([`HypercubeContractPreparer`]) covering last-arrival
//! staged and last-arrival shuffle Stream-K contractions.

use core::num::NonZeroUsize;
use std::borrow::Cow;

use cubecl::features::AtomicUsage;
use cubecl::ir::{ElemType, Type, UIntKind};
use cubecl::tile::launch::{CopyEngine, Decline, MoveFill, VectorRequirement, Vectorization};
use cubecl::tile::layout::ElemAlignment;
use cubecl::tile::space::CubeOrder;
use cubecl::tile::stage::Pipelining;
use cubecl::tile::{Dimension, Space};
use cubek_microkernel::matmul::cube::{
    CubeMeet, CubeShuffleMatmulMicrokernel, CubeShuffleMatmulMicrokernelSettings, CubeStagedFill,
    CubeStagedNeighbours, CubeStagedWindowPlacement,
};
use cubek_microkernel::matmul::hypercube::{
    HypercubeStagedMatmulMicrokernel, HypercubeStagedMatmulMicrokernelSettings,
};
use cubek_microkernel::matmul::{
    MatmulBlocks, MatmulMicrokernel, MatmulOperand, MatmulOperands, MatmulOutputWrite,
    MatmulRowsKind, MatmulWorkItem,
};
use cubek_std::Hardware;
use cubek_std::layout::stored::{BlockScales, Packing};
use cubek_std::matmul_dimensions::{KB, KI, M, N};
use cubek_std::microkernel::{CubeStaging, GlobalStream, KernelEstimate, Microkernel};
use cubek_std::routine::{CubeResources, Grid};
use cubek_std::scope::Scope;
use cubek_std::sink::SinkContract;

use super::block_scaled::check_block_scaled_step;
use super::cube_shuffle::{CUBE_SHUFFLE_CAPPED_BATCHED, packed_in_slots_output_width};
use super::cube_staged::{
    check_decoded_widths, check_tma_fill, prepare_landed_first, widths_in_blocks,
};
use super::specs::{
    MATMUL_ATOMIC_U32_UNSUPPORTED, MATMUL_PACKED_WALK_PAST_K, MATMUL_WORKSPACE_REQUIRED,
    MATMUL_WORKSPACE_TOO_SMALL, MATMUL_ZERO_EXTENT_UNSUPPORTED, TILED_CONTRACT_UNSUPPORTED,
    TiledContractProblem, TiledContractSpecs, TiledPartitioning, TiledView,
};
use crate::launch::contract_meta::ContractBindMeta;
use crate::planning::{
    ContractMicrokernel, HypercubeShuffleContractNode, MicrokernelNode, StagePlan,
};
use crate::prepare::extract::{StageBlueprintMeta, StageExtractor, StageLaunch};
use crate::prepare::stage::PreparedStage;
use crate::prepare::workspace::{WorkspaceLayout, WorkspacePolicy};
use crate::settings::HypercubeTiledContractSettings;

/// Shared-memory bytes reserved per cube for last-arrival count broadcast.
const ARRIVAL_SLOT_BYTES: usize = size_of::<u32>();

/// Declined when a last-arrival contraction runs on a device that does not report hardware workers.
pub const HYPERCUBE_CONTRACT_UNSIZED: Decline = Decline::Unserved {
    why: "the last-arrival routine sizes its grid by the device's workers, which this device does not report",
};

/// Declined when hypercube shuffle last-arrival receives a plain float rhs.
pub const HYPERCUBE_SHUFFLE_PACKED_RHS_ONLY: Decline = Decline::Unserved {
    why: "the hypercube shuffle last-arrival routine reads a packed rhs only",
};

/// Declined when hypercube shuffle last-arrival is given software planes or non-K-blocked scales.
pub const HYPERCUBE_SHUFFLE_FRAGMENT_PLANES_ONLY: Decline = Decline::Unserved {
    why: "the hypercube shuffle last-arrival routine runs tensor-core fragment planes over a K-blocked packed rhs",
};

/// Declined when cross-cube device memory visibility is unavailable.
pub const HYPERCUBE_NO_DEVICE_MEMORY_SCOPE: Decline = Decline::Unserved {
    why: "the hypercube last-arrival routine requires device-scope memory visibility between cubes",
};

/// Prepares hypercube-scope last-arrival tiled contractions (`Staged` and `Shuffle`).
pub struct HypercubeContractPreparer;

impl HypercubeContractPreparer {
    /// Purely prepares a hypercube-scope tiled contraction `stage` on `hw` under `settings` and
    /// `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when the stage carries an epilogue, indexed/multi-role/zero-extent
    /// inputs, missing device-memory scope or `u32` atomics, insufficient `workspace`, or
    /// microkernel/grid/sink refusals.
    pub fn prepare(
        hw: &Hardware,
        stage: &StagePlan,
        specs: &TiledContractSpecs,
        settings: &HypercubeTiledContractSettings,
        workspace: WorkspacePolicy,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        if specs.epilogue.is_some() {
            return Err(TILED_CONTRACT_UNSUPPORTED);
        }
        let problem = specs.resolve(hw, contract)?;
        match *settings {
            HypercubeTiledContractSettings::Staged {
                microkernel,
                cubes_per_worker_count,
            } => Self::prepare_staged(
                hw,
                stage,
                &problem,
                microkernel,
                cubes_per_worker_count,
                workspace,
                contract,
                include_estimate,
            ),
            HypercubeTiledContractSettings::Shuffle {
                microkernel,
                cubes_per_worker_count,
            } => Self::prepare_shuffle(
                hw,
                stage,
                &problem,
                microkernel,
                cubes_per_worker_count,
                workspace,
                contract,
                include_estimate,
            ),
        }
    }
}

impl HypercubeContractPreparer {
    #[allow(
        clippy::too_many_arguments,
        reason = "internal hypercube-staged preparer"
    )]
    fn prepare_staged(
        hw: &Hardware,
        stage: &StagePlan,
        problem: &TiledContractProblem,
        settings: HypercubeStagedMatmulMicrokernelSettings,
        cubes_per_worker_count: NonZeroUsize,
        workspace: WorkspacePolicy,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        prepare_landed_first(hw, &settings.cube, |fill| {
            Self::prepare_staged_filled(
                hw,
                stage,
                problem,
                settings,
                cubes_per_worker_count,
                fill,
                workspace,
                contract,
                include_estimate,
            )
        })
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "internal hypercube-staged fill preparer"
    )]
    fn prepare_staged_filled(
        hw: &Hardware,
        stage: &StagePlan,
        problem: &TiledContractProblem,
        settings: HypercubeStagedMatmulMicrokernelSettings,
        cubes_per_worker_count: NonZeroUsize,
        fill: CubeStagedFill,
        workspace: WorkspacePolicy,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        problem.check_unindexed()?;
        problem.check_single_role()?;
        check_nonzero_extents(problem)?;
        check_u32_atomics(hw)?;

        let stated = build_staged_item(hw, problem, &settings, fill)?;
        let read = problem.read_as(stated.2.statement().planned_space);
        let problem: &TiledContractProblem = &read;
        let (view, item, microkernel) = match read {
            Cow::Borrowed(_) => stated,
            Cow::Owned(_) => build_staged_item(hw, problem, &settings, fill)?,
        };
        let by_tma = fill.engine == CopyEngine::Tma;
        let block_scales =
            problem.block_scales_for(microkernel.statement().block_scales, by_tma)?;
        if microkernel.cube().decoded().is_some() {
            view.check_reads(hw)?;
        }
        if microkernel.cube().plane().instruction().block_scaled() {
            check_block_scaled_step(hw, &item.packings(), microkernel.cube().plane(), by_tma)?;
        }
        let target = hypercube_cubes(hw, cubes_per_worker_count)?;
        let dimensions = [item.dimensions.m, item.dimensions.n];
        let cube_space = view
            .shared_partitioning(microkernel.cube().statement().tiling, &dimensions, target)
            .cube_space();
        let contracted = microkernel.cube().contracted(&item);
        let neighbours = CubeStagedNeighbours {
            windows: CubeStagedWindowPlacement::BesideStages,
            routine_bytes: ARRIVAL_SLOT_BYTES,
        };
        let resolved =
            microkernel.resolve(hw, &contracted, item.packings(), &cube_space, neighbours)?;
        if by_tma {
            check_tma_fill(
                hw,
                problem,
                &contracted,
                &cube_space,
                resolved.microkernel.cube(),
            )?;
        }
        let partitioning = view.shared_partitioning(
            resolved.microkernel.cube().launch_tiling(),
            &dimensions,
            target,
        );
        if item.blocks.is_some()
            && [KB, KI]
                .into_iter()
                .any(|dim| partitioning.as_tile().overhangs(dim))
        {
            return Err(MATMUL_PACKED_WALK_PAST_K);
        }
        check_decoded_widths(
            resolved.microkernel.cube(),
            problem,
            &item,
            &resolved.storage,
        )?;
        let resources = CubeResources {
            plane_width: resolved.plane_width,
            shared_memory: resolved.shared_memory_bytes,
        };
        let microkernel = resolved.microkernel;
        let grid = Grid::new(hw, partitioning.as_tile(), resources)?;
        let layout = staged_workspace_layout(problem, item.blocks.as_ref(), &partitioning)?;
        let partials_start_bytes = check_workspace_policy(workspace, &layout)?;
        let widths = hypercube_staged_widths(
            hw,
            problem,
            &item,
            &microkernel,
            &partitioning,
            &resolved.storage,
            partials_start_bytes,
        );
        partitioning.check_storage_tiles(
            problem,
            item.blocks.as_ref(),
            widths,
            block_scales,
            &grid.launch.cube_count,
        )?;
        let compiled = partitioning.kernel_compiling(&problem.compiled_dims(item.blocks.as_ref()));
        let est_partitioning = partitioning.clone();
        let statement = microkernel.statement();
        let masks_out = microkernel.output_write(problem.layouts.out) == MatmulOutputWrite::Masked;
        let registers_per_unit_count = Some(
            microkernel
                .cube()
                .plane()
                .registers_per_unit(&contracted, grid.planes().width),
        );
        let contract_meta = Box::new(ContractBindMeta {
            fill_engine: statement.fill_engine,
            orders: statement.orders,
            block_scales,
            tma_block_scales: statement.block_scales,
            outer_scale: statement.outer_scale,
            planned_space: statement.planned_space,
            decoded_stage: statement.decoded_stage,
            stage: Some(partitioning.stage()),
            kernel_elements: contracted.kernel_elements(),
            is_block_scaled: microkernel.cube().plane().instruction().block_scaled(),
            streaming_rhs: false,
            roles: problem.roles,
            rows_kind: MatmulRowsKind::Tiled,
            overhangs_output: partitioning.overhangs_output(),
            box_row_count: partitioning.rows() as usize,
            box_col_count: partitioning.columns() as usize,
            box_k_count: partitioning.k_run() as usize,
            registers_per_unit_count,
            ring_held_in_registers: false,
            distributed_batches: partitioning.batch_dimensions().to_vec(),
        });
        let launch = StageLaunch {
            scope: Scope::Hypercube,
            partitioning: partitioning.into_tile(),
            resources,
            lane_count: widths.out,
            output_element_count: problem.output_element_count(),
            out_elem_size_bytes: problem.elements.out.size(),
            supports_sink: true,
            workspace_layout: Some(layout),
        };
        let meta = StageBlueprintMeta {
            storage: resolved.storage,
            tile_slot_count: microkernel.cube().pipelining().stage_count() as u16,
            operand_widths: Some([widths.lhs, widths.rhs, widths.out]),
            masks_out,
            cube_order: CubeOrder::RowMajor,
            compiled_partitioning: Some(compiled),
            contract_meta: Some(contract_meta),
            ..StageBlueprintMeta::default()
        };
        StageExtractor::new(stage).finalize_prepared_grid(
            hw,
            contract,
            include_estimate,
            grid,
            launch,
            &[],
            MicrokernelNode::Contract(ContractMicrokernel::HypercubeStaged(Box::new(
                resolved.walk,
            ))),
            meta,
            |grid, estimate| {
                estimate_hypercube_staged(
                    problem,
                    &item,
                    &microkernel,
                    &est_partitioning,
                    layout.partials_bytes as u64,
                    grid,
                    estimate,
                );
            },
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "internal hypercube-shuffle preparer"
    )]
    fn prepare_shuffle(
        hw: &Hardware,
        stage: &StagePlan,
        problem: &TiledContractProblem,
        settings: CubeShuffleMatmulMicrokernelSettings,
        cubes_per_worker_count: NonZeroUsize,
        workspace: WorkspacePolicy,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        problem.check_unindexed()?;
        problem.check_single_role()?;
        problem.check_outer_scales()?;
        check_nonzero_extents(problem)?;
        let Some(packing) = problem.inputs.rhs.packing() else {
            return Err(HYPERCUBE_SHUFFLE_PACKED_RHS_ONLY);
        };
        if !hw.properties.features.device_memory_scope {
            return Err(HYPERCUBE_NO_DEVICE_MEMORY_SCOPE);
        }
        check_u32_atomics(hw)?;
        let workers = hw
            .workers()
            .and_then(|w| NonZeroUsize::new(w as usize))
            .ok_or(HYPERCUBE_CONTRACT_UNSIZED)?;

        let stated = TiledView::new(problem, MatmulRowsKind::Whole)?.work_item();
        let planning = CubeShuffleMatmulMicrokernel::best(hw, &stated, &settings)?;
        let read = problem.read_as(planning.statement().planned_space);
        let problem: &TiledContractProblem = &read;
        let packing = problem.inputs.rhs.packing().unwrap_or(packing);
        let view = TiledView::new(problem, MatmulRowsKind::Whole)?;
        view.check_reads(hw)?;
        let item = view.work_item();
        let microkernel = match read {
            Cow::Borrowed(_) => planning,
            Cow::Owned(_) => CubeShuffleMatmulMicrokernel::best(hw, &item, &settings)?,
        };
        let microkernel = microkernel.with_meet(CubeMeet::InSlots);

        let Some(statement) = microkernel.statement_for_shared_k() else {
            return Err(HYPERCUBE_SHUFFLE_FRAGMENT_PLANES_ONLY);
        };
        let Some(step_blocks) = microkernel.cube_k_step_blocks() else {
            return Err(HYPERCUBE_SHUFFLE_FRAGMENT_PLANES_ONLY);
        };
        let Some(blocks) = item.blocks else {
            return Err(HYPERCUBE_SHUFFLE_PACKED_RHS_ONLY);
        };
        if !view.distributed_batch_dimensions().is_empty() {
            return Err(CUBE_SHUFFLE_CAPPED_BATCHED);
        }
        let output: Vec<Dimension> = blocks
            .restated_dims(M, N, 1)
            .into_iter()
            .map(|(dim, _, _)| dim)
            .collect();
        let dimensions = [item.dimensions.m, item.dimensions.n];
        if output != dimensions {
            return Err(HYPERCUBE_SHUFFLE_FRAGMENT_PLANES_ONLY);
        }
        if !blocks.k.is_multiple_of(step_blocks) {
            return Err(MATMUL_PACKED_WALK_PAST_K);
        }

        let boxes = problem.n.div_ceil(microkernel.box_columns()).max(1);
        let k_steps = (blocks.k / step_blocks).max(1);
        let line = boxes.saturating_mul(k_steps);
        let target = workers.saturating_mul(cubes_per_worker_count);
        let cubes = NonZeroUsize::new(target.get().min(line)).expect("line is at least one");
        let partitioning = view.shared_partitioning(statement.tiling, &dimensions, cubes);
        let past_k = [KB, KI]
            .into_iter()
            .any(|dim| partitioning.as_tile().overhangs(dim));
        if past_k {
            return Err(MATMUL_PACKED_WALK_PAST_K);
        }

        let layout = shuffle_workspace_layout(problem, &output, &partitioning)?;
        let partials_start_bytes = check_workspace_policy(workspace, &layout)?;

        let mut widths = problem.resolve_packed_widths(hw, &packing, &partitioning);
        widths.out = packed_in_slots_output_width(
            hw,
            problem,
            &partitioning,
            microkernel.box_columns(),
            Some((problem.sum(), partials_start_bytes)),
        );
        let shared_memory = microkernel.shared_memory_for_output(
            hw,
            &item,
            partitioning.cells(),
            problem.sum(),
            widths.out,
        ) + ARRIVAL_SLOT_BYTES;
        let resources = CubeResources {
            plane_width: microkernel.plane_width() as u32,
            shared_memory,
        };
        let grid = Grid::new(hw, partitioning.as_tile(), resources)?;
        partitioning.check_storage_tiles(
            problem,
            item.blocks.as_ref(),
            widths,
            MatmulOperands::all(BlockScales::Fields),
            &grid.launch.cube_count,
        )?;
        let compiled = partitioning.kernel_compiling(&problem.compiled_dims(item.blocks.as_ref()));
        let reads = microkernel.reads(&item);
        let est_rows = view.rows();
        let est_box_columns = partitioning.columns();
        let est_leaf = partitioning.leaf();
        let est_cells = partitioning.cells();
        let mk_statement = microkernel.statement();
        let masks_out = microkernel.output_write(problem.layouts.out) == MatmulOutputWrite::Masked;
        let contract_meta = Box::new(ContractBindMeta {
            fill_engine: CopyEngine::Units,
            orders: mk_statement.orders,
            block_scales: MatmulOperands::all(BlockScales::Fields),
            tma_block_scales: mk_statement.block_scales,
            outer_scale: mk_statement.outer_scale,
            planned_space: mk_statement.planned_space,
            decoded_stage: mk_statement.decoded_stage,
            stage: None,
            kernel_elements: item.kernel_elements(),
            is_block_scaled: false,
            streaming_rhs: true,
            roles: problem.roles,
            rows_kind: MatmulRowsKind::Whole,
            overhangs_output: partitioning.overhangs_output(),
            box_row_count: partitioning.rows() as usize,
            box_col_count: partitioning.columns() as usize,
            box_k_count: partitioning.k_run() as usize,
            registers_per_unit_count: None,
            ring_held_in_registers: false,
            distributed_batches: partitioning.batch_dimensions().to_vec(),
        });
        let launch = StageLaunch {
            scope: Scope::Hypercube,
            partitioning: partitioning.into_tile(),
            resources,
            lane_count: widths.out,
            output_element_count: problem.output_element_count(),
            out_elem_size_bytes: problem.elements.out.size(),
            supports_sink: true,
            workspace_layout: Some(layout),
        };
        let meta = StageBlueprintMeta {
            operand_widths: Some([widths.lhs, widths.rhs, widths.out]),
            masks_out,
            cube_order: CubeOrder::RowMajor,
            compiled_partitioning: Some(compiled),
            contract_meta: Some(contract_meta),
            ..StageBlueprintMeta::default()
        };
        StageExtractor::new(stage).finalize_prepared_grid(
            hw,
            contract,
            include_estimate,
            grid,
            launch,
            &[],
            MicrokernelNode::Contract(ContractMicrokernel::HypercubeShuffle(Box::new(
                HypercubeShuffleContractNode {
                    microkernel: microkernel.resolved(),
                    reads,
                },
            ))),
            meta,
            |grid, estimate| {
                estimate_hypercube_shuffle(
                    problem,
                    &packing,
                    &item,
                    &microkernel,
                    est_rows,
                    est_box_columns,
                    &est_leaf,
                    est_cells,
                    layout.partials_bytes as u64,
                    grid,
                    estimate,
                );
            },
        )
    }
}

fn check_nonzero_extents(problem: &TiledContractProblem) -> Result<(), Decline> {
    if problem.stated_rows == 0
        || problem.n == 0
        || problem.k == 0
        || problem.batches.iter().any(|&(_, ext)| ext == 0)
    {
        return Err(MATMUL_ZERO_EXTENT_UNSUPPORTED);
    }
    Ok(())
}

fn check_u32_atomics(hw: &Hardware) -> Result<(), Decline> {
    let u32_atomic = Type::atomic(ElemType::UInt(UIntKind::U32));
    if !hw
        .properties
        .atomic_type_usage(u32_atomic)
        .is_superset(AtomicUsage::Add | AtomicUsage::LoadStore)
    {
        return Err(MATMUL_ATOMIC_U32_UNSUPPORTED);
    }
    Ok(())
}

fn hypercube_cubes(hw: &Hardware, cubes_per_worker: NonZeroUsize) -> Result<NonZeroUsize, Decline> {
    let workers = hw
        .workers()
        .and_then(|w| NonZeroUsize::new(w as usize))
        .ok_or(HYPERCUBE_CONTRACT_UNSIZED)?;
    Ok(workers.saturating_mul(cubes_per_worker))
}

fn build_staged_item<'a>(
    hw: &Hardware,
    problem: &'a TiledContractProblem,
    settings: &HypercubeStagedMatmulMicrokernelSettings,
    fill: CubeStagedFill,
) -> Result<
    (
        TiledView<'a>,
        MatmulWorkItem,
        HypercubeStagedMatmulMicrokernel,
    ),
    Decline,
> {
    let view = TiledView::new(problem, MatmulRowsKind::Tiled)?;
    let item = view.work_item();
    let microkernel = pick_hypercube_staged(hw, &item, settings, fill)?;
    Ok((view, item, microkernel))
}

fn pick_hypercube_staged(
    hw: &Hardware,
    item: &MatmulWorkItem,
    settings: &HypercubeStagedMatmulMicrokernelSettings,
    fill: CubeStagedFill,
) -> Result<HypercubeStagedMatmulMicrokernel, Decline> {
    HypercubeStagedMatmulMicrokernel::admits(item)?;
    let landed = fill.engine == CopyEngine::Tma;
    HypercubeStagedMatmulMicrokernel::candidates(hw, item, settings)
        .filter(|candidate| {
            !landed || item.blocks.is_some() || candidate.cube().decoded().is_none()
        })
        .find_map(|candidate| candidate.with_fill(fill.engine).summed(hw, item))
        .ok_or(Decline::Unserved {
            why: HypercubeStagedMatmulMicrokernel::DECLINE,
        })
}

fn staged_workspace_layout(
    problem: &TiledContractProblem,
    blocks: Option<&MatmulBlocks>,
    partitioning: &TiledPartitioning,
) -> Result<WorkspaceLayout, Decline> {
    let output: Vec<Dimension> = match blocks {
        None => vec![M, N],
        Some(blocks) => blocks
            .restated_dims(M, N, 1)
            .into_iter()
            .map(|(dim, _, _)| dim)
            .collect(),
    };
    let dimensions: Vec<Dimension> = partitioning
        .batch_dimensions()
        .iter()
        .copied()
        .chain(output)
        .collect();
    build_workspace_layout(problem, &dimensions, partitioning)
}

fn shuffle_workspace_layout(
    problem: &TiledContractProblem,
    output: &[Dimension],
    partitioning: &TiledPartitioning,
) -> Result<WorkspaceLayout, Decline> {
    build_workspace_layout(problem, output, partitioning)
}

fn build_workspace_layout(
    problem: &TiledContractProblem,
    dimensions: &[Dimension],
    partitioning: &TiledPartitioning,
) -> Result<WorkspaceLayout, Decline> {
    let tile_part = partitioning.as_tile();
    let value_count_u64 = tile_part
        .arrival_slots(dimensions)
        .iter()
        .try_fold(1u64, |acc, &extent| acc.checked_mul(extent as u64))
        .ok_or(MATMUL_WORKSPACE_TOO_SMALL)?;
    let value_count = usize::try_from(value_count_u64).map_err(|_| MATMUL_WORKSPACE_TOO_SMALL)?;
    let partials_bytes = value_count
        .checked_mul(problem.sum().size())
        .ok_or(MATMUL_WORKSPACE_TOO_SMALL)?;
    let arrival_count = tile_part.arrival_counters();
    let arrivals_bytes = arrival_count
        .checked_mul(size_of::<u32>())
        .ok_or(MATMUL_WORKSPACE_TOO_SMALL)?;
    Ok(WorkspaceLayout {
        value_count,
        index_count: 0,
        arrival_count,
        partials_bytes,
        partial_indices_bytes: 0,
        arrivals_bytes,
    })
}

fn check_workspace_policy(
    policy: WorkspacePolicy,
    layout: &WorkspaceLayout,
) -> Result<u64, Decline> {
    match policy {
        WorkspacePolicy::Absent => Err(MATMUL_WORKSPACE_REQUIRED),
        WorkspacePolicy::Unbounded => Ok(0),
        WorkspacePolicy::Bounded(budget) => match budget.holds(layout) {
            true => Ok(budget.partials_start_bytes),
            false => Err(MATMUL_WORKSPACE_TOO_SMALL),
        },
    }
}

fn hypercube_staged_widths(
    hw: &Hardware,
    problem: &TiledContractProblem,
    item: &MatmulWorkItem,
    microkernel: &HypercubeStagedMatmulMicrokernel,
    partitioning: &TiledPartitioning,
    storage: &cubecl::tile::StageStorage,
    partials_start_bytes: u64,
) -> MatmulOperands<usize> {
    let sum = problem.sum();
    let partials_start = ElemAlignment::at_start(partials_start_bytes, sum.size());
    let sum_ceiling = hw.vector_ceiling(sum);
    match item.blocks {
        None => {
            let mut vectorization = Vectorization::new();
            microkernel.vectorize(&partitioning.cube_space(), &mut vectorization);
            vectorization.require(VectorRequirement::Access {
                operand: MatmulOperand::Out,
                elements: sum_ceiling,
            });
            vectorization.require(VectorRequirement::Aligned {
                operand: MatmulOperand::Out,
                alignment: partials_start,
            });
            problem.resolve_float_widths(hw, microkernel, partitioning, vectorization)
        }
        Some(_) => widths_in_blocks(
            hw,
            problem,
            item,
            microkernel.cube(),
            partitioning,
            storage,
            |vectorization| {
                vectorization.require(VectorRequirement::Access {
                    operand: MatmulOperand::Out,
                    elements: sum_ceiling,
                });
                vectorization.require(VectorRequirement::Aligned {
                    operand: MatmulOperand::Out,
                    alignment: partials_start,
                });
            },
        ),
    }
}

fn one_run_partitioning(partitioning: &TiledPartitioning, cubes: usize) -> TiledPartitioning {
    let space = partitioning.as_tile().space();
    let (boxes_m, boxes_n) = partitioning.cubes();
    let batches: usize = partitioning
        .batch_dimensions()
        .iter()
        .map(|&dim| space.extent(dim))
        .product();
    let tiles = boxes_m * boxes_n * batches;
    let walked = partitioning.dimensions_kind().walked();
    let cube = partitioning.cube_space().space;
    let depth = partitioning.stage().extent(walked);
    let line = tiles * cube.extent(walked).div_ceil(depth);
    let run = line.div_ceil(cubes) * depth;
    let extents: Vec<(Dimension, usize)> = cube
        .extents()
        .map(|(dim, ext)| (dim, if dim == walked { run } else { ext }))
        .collect();
    TiledPartitioning::new(
        partitioning.as_tile().clone(),
        Space::new(&extents),
        partitioning.batch_dimensions().to_vec(),
        partitioning.rows_kind(),
    )
}

fn estimate_hypercube_staged(
    problem: &TiledContractProblem,
    item: &MatmulWorkItem,
    microkernel: &HypercubeStagedMatmulMicrokernel,
    partitioning: &TiledPartitioning,
    partials_bytes: u64,
    grid: &Grid,
    estimate: &mut KernelEstimate,
) {
    let cubes = grid.cubes().expect("a static grid") as usize;
    let run = one_run_partitioning(partitioning, cubes);
    microkernel.estimate(item, &run.cube_space(), grid.planes(), estimate);
    if let Some(staging) = estimate.staging.as_mut() {
        let totals = problem.operand_bytes();
        for (stream, total) in
            staging
                .reads
                .iter_mut()
                .zip([totals.lhs, totals.rhs, partials_bytes])
        {
            stream.operand_bytes = Some(total);
        }
        for (stream, total) in staging.writes.iter_mut().zip([totals.out, partials_bytes]) {
            stream.operand_bytes = Some(total);
        }
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "analytical hypercube-shuffle staging estimate"
)]
fn estimate_hypercube_shuffle(
    problem: &TiledContractProblem,
    packing: &Packing,
    item: &MatmulWorkItem,
    microkernel: &CubeShuffleMatmulMicrokernel,
    rows_count: usize,
    box_columns: u64,
    leaf: &Space,
    cells: usize,
    partials_bytes: u64,
    grid: &Grid,
    estimate: &mut KernelEstimate,
) {
    let [rows, k] = [rows_count as u64, problem.k as u64];
    let box_cols = box_columns.max(1);
    let boxes = (problem.n as u64).div_ceil(box_cols).max(1);
    let planes = microkernel.planes_along_k().get() as u64;
    let step_k = (microkernel.step_depth(leaf) as u64 * planes).max(1);
    let k_steps = k.div_ceil(step_k).max(1);
    let line = boxes * k_steps;
    let cubes = grid.cubes().expect("a static grid").max(1);
    let run_steps = line.div_ceil(cubes);
    let avg_k = (boxes * k).div_ceil(cubes);
    let totals = problem.operand_bytes();

    let lhs_bytes = rows * problem.inputs.lhs.bytes(avg_k as usize) as u64;
    let lhs_run = problem.inputs.lhs.bytes(k.min(avg_k) as usize);
    let rhs_bytes = totals.rhs / cubes;
    let rhs_run = packing.bytes(k.min(avg_k) as usize);
    let out_size = item.elements.out.size() as u64;
    let out_bytes = totals.out.div_ceil(cubes);
    let sum_size = item.sum.size() as u64;
    let carry_bytes = (partials_bytes / cubes).min((cells as u64) * sum_size);

    estimate.staging = Some(CubeStaging {
        shared_reads: 0,
        shared_writes: 0,
        operations: 2.0 * (rows * box_cols * avg_k) as f64,
        reads: vec![
            GlobalStream {
                bytes: lhs_bytes,
                run_bytes: lhs_run,
                operand_bytes: Some(totals.lhs),
            },
            GlobalStream {
                bytes: rhs_bytes,
                run_bytes: rhs_run,
                operand_bytes: Some(totals.rhs),
            },
            GlobalStream {
                bytes: carry_bytes,
                run_bytes: (box_cols * sum_size) as usize,
                operand_bytes: Some(partials_bytes),
            },
        ],
        writes: vec![
            GlobalStream {
                bytes: out_bytes,
                run_bytes: (box_cols * out_size) as usize,
                operand_bytes: Some(totals.out),
            },
            GlobalStream {
                bytes: carry_bytes,
                run_bytes: (box_cols * sum_size) as usize,
                operand_bytes: Some(partials_bytes),
            },
        ],
        stages: run_steps,
        slot_count: 1,
        pipelining: Pipelining::SINGLE,
        engine: CopyEngine::Units,
        fill: MoveFill::AsStored,
        drain_atomics: 0,
    });
    microkernel.estimate(item, &(), grid.planes(), estimate);
}
