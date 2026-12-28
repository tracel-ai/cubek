//! Cube-scope shuffle tiled contraction preparer ([`CubeShuffleContractPreparer`]) covering
//! direct and region-handoff (with optional fused region epilogue) cube shuffles.

use core::num::NonZeroUsize;
use std::borrow::Cow;

use cubecl::ir::ElemType;
use cubecl::tile::launch::{CopyEngine, Decline, MoveFill, VectorRequirement, Vectorization};
use cubecl::tile::layout::ElemAlignment;
use cubecl::tile::space::CubeOrder;
use cubecl::tile::stage::Pipelining;
use cubek_microkernel::matmul::cube::{
    CubeMeet, CubeShuffleMatmulMicrokernel, CubeShuffleMatmulMicrokernelSettings,
    CubeShuffleRhsLoad,
};
use cubek_microkernel::matmul::{
    MatmulLayout, MatmulMicrokernel, MatmulOperand, MatmulOperands, MatmulRowsKind, MatmulWorkItem,
};
use cubek_std::Hardware;
use cubek_std::layout::BindingOrder;
use cubek_std::layout::stored::{BlockScales, Packing};
use cubek_std::matmul_dimensions::{K, M, N, NI};
use cubek_std::microkernel::{CubeStaging, GlobalStream, KernelEstimate, Microkernel};
use cubek_std::routine::{CubeResources, Grid};
use cubek_std::scope::Scope;
use cubek_std::sink::SinkContract;

use super::cube_staged::CubeStagedContractPreparer;
use super::epilogue::RegionEpilogueExtractor;
use super::specs::{TiledContractProblem, TiledContractSpecs};
use super::tiled_partitioning::TiledPartitioning;
use super::tiled_view::TiledView;
use crate::launch::bind_meta::StageBindMeta;
use crate::launch::contract_meta::ContractBindMeta;
use crate::planning::{ContractMicrokernel, CubeRegionContractKind, MicrokernelNode, StagePlan};
use crate::prepare::extract::{StageBlueprintMeta, StageExtractor, StageLaunch};
use crate::prepare::stage::PreparedStage;
use crate::settings::CubeShuffleStoreKind;

/// Declined when a float rhs requests a block-reading or worker-capped cube shuffle.
pub const CUBE_SHUFFLE_PACKED_ONLY: Decline = Decline::Unserved {
    why: "a cube shuffle reads by block, and caps its launch, against a packed rhs only",
};

/// Declined when a worker-capped cube shuffle is requested on a batched product.
pub const CUBE_SHUFFLE_CAPPED_BATCHED: Decline = Decline::Unserved {
    why: "a cube shuffle's capped launch walks one dimension of boxes, not batches beside them",
};

/// Declined when a worker-capped cube shuffle is requested on a device without reported workers.
pub const CUBE_SHUFFLE_PERSISTENT_UNSIZED: Decline = Decline::Unserved {
    why: "a cube shuffle's launch is capped at cubes a compute unit, and the device does \
          not say how many compute units it has",
};

/// Declined when a region-handoff cube shuffle is given a plain float rhs.
pub const CUBE_SHUFFLE_REGION_PACKED_RHS_ONLY: Decline = Decline::Unserved {
    why: "a cube shuffle region launch reads a packed rhs only",
};

/// Prepares cube-scope shuffle contractions (`Direct` and `Region`).
pub struct CubeShuffleContractPreparer;

impl CubeShuffleContractPreparer {
    /// Purely prepares a cube-scope shuffle contraction `stage` on `hw`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when an epilogue is combined with `Direct` store, when packed/region/
    /// persistent constraints fail, or when the microkernel, grid, or sink contract declines.
    #[allow(
        clippy::too_many_arguments,
        reason = "forwards unpacked CubeTiledContractSettings::Shuffle knobs directly to preparation"
    )]
    pub fn prepare(
        hw: &Hardware,
        stage: &StagePlan,
        specs: &TiledContractSpecs,
        microkernel: &CubeShuffleMatmulMicrokernelSettings,
        cubes_per_worker_count: Option<NonZeroUsize>,
        store: CubeShuffleStoreKind,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        if store != CubeShuffleStoreKind::Region {
            specs.check_no_epilogue()?;
        }
        let problem = specs.resolve(hw, contract)?;
        match store {
            CubeShuffleStoreKind::Direct => Self::prepare_direct(
                hw,
                stage,
                &problem,
                microkernel,
                cubes_per_worker_count,
                contract,
                include_estimate,
            ),
            CubeShuffleStoreKind::Region => Self::prepare_region(
                hw,
                stage,
                &problem,
                microkernel,
                cubes_per_worker_count,
                contract,
                include_estimate,
            ),
        }
    }

    /// Resolves a packed cube-shuffle problem into its restated problem, rhs packing, and
    /// microkernel.
    pub fn resolve_packed<'p>(
        hw: &Hardware,
        problem: &'p TiledContractProblem,
        fallback_packing: Packing,
        settings: &CubeShuffleMatmulMicrokernelSettings,
        force_in_slots: bool,
    ) -> Result<
        (
            Cow<'p, TiledContractProblem>,
            Packing,
            CubeShuffleMatmulMicrokernel,
        ),
        Decline,
    > {
        let stated = TiledView::new(problem, MatmulRowsKind::Whole)?.work_item();
        let planning = CubeShuffleMatmulMicrokernel::best(hw, &stated, settings)?;
        let read = problem.read_as(planning.statement().planned_space);
        let packing = read.rhs_packing().unwrap_or(fallback_packing);
        let view = TiledView::new(&read, MatmulRowsKind::Whole)?;
        view.check_reads(hw)?;
        let microkernel = match read {
            Cow::Borrowed(_) => planning,
            Cow::Owned(_) => CubeShuffleMatmulMicrokernel::best(hw, &view.work_item(), settings)?,
        };
        let microkernel = match force_in_slots {
            true => microkernel.with_meet(CubeMeet::InSlots),
            false => microkernel,
        };
        Ok((read, packing, microkernel))
    }

    /// Output vector width for a packed cube-shuffle or hypercube-shuffle launch meeting in slots.
    pub fn packed_in_slots_output_width(
        hw: &Hardware,
        problem: &TiledContractProblem,
        partitioning: &TiledPartitioning,
        box_columns: usize,
        last_arrival: Option<(ElemType, u64)>,
    ) -> usize {
        let out = MatmulOperand::Out;
        let mut vec = Vectorization::new();
        CubeStagedContractPreparer::require_alignment(problem, out, BindingOrder::Stated, &mut vec);
        vec.require(VectorRequirement::Access {
            operand: out,
            elements: box_columns,
        });
        vec.require(VectorRequirement::Access {
            operand: out,
            elements: problem.n,
        });
        partitioning.require_masked_if_overhanging(&mut vec, out, NI);
        let mut ceiling = hw.vector_ceiling(problem.elements.out).min(box_columns);
        if let Some((sum, partials_start_bytes)) = last_arrival {
            let sum_ceiling = hw.vector_ceiling(sum);
            vec.require(VectorRequirement::Access {
                operand: out,
                elements: sum_ceiling,
            });
            vec.require(VectorRequirement::Aligned {
                operand: out,
                alignment: ElemAlignment::at_start(partials_start_bytes, sum.size()),
            });
            ceiling = ceiling.min(sum_ceiling);
        }
        vec.width(out, |_| ceiling)
    }
}

impl CubeShuffleContractPreparer {
    #[allow(
        clippy::too_many_arguments,
        reason = "internal direct cube-shuffle preparer"
    )]
    fn prepare_direct(
        hw: &Hardware,
        stage: &StagePlan,
        problem: &TiledContractProblem,
        settings: &CubeShuffleMatmulMicrokernelSettings,
        cubes_per_worker_count: Option<NonZeroUsize>,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        problem.check_unindexed()?;
        problem.check_single_role()?;
        match problem.rhs_packing() {
            Some(packing) => Self::prepare_direct_packed(
                hw,
                stage,
                problem,
                &packing,
                settings,
                cubes_per_worker_count,
                contract,
                include_estimate,
            ),
            None => Self::prepare_direct_float(
                hw,
                stage,
                problem,
                settings,
                cubes_per_worker_count,
                contract,
                include_estimate,
            ),
        }
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "internal float cube-shuffle preparer"
    )]
    fn prepare_direct_float(
        hw: &Hardware,
        stage: &StagePlan,
        problem: &TiledContractProblem,
        settings: &CubeShuffleMatmulMicrokernelSettings,
        cubes_per_worker_count: Option<NonZeroUsize>,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        problem.check_plain()?;
        if cubes_per_worker_count.is_some() || settings.rhs_load() != CubeShuffleRhsLoad::AsStored {
            return Err(CUBE_SHUFFLE_PACKED_ONLY);
        }
        let view = TiledView::new(problem, MatmulRowsKind::Whole)?;
        let item = view.work_item();
        let microkernel = CubeShuffleMatmulMicrokernel::best(hw, &item, settings)?;
        let partitioning =
            view.partitioning(microkernel.statement().tiling, &[M, N], CubeOrder::RowMajor);
        let mut vectorization = Vectorization::new();
        microkernel.vectorize(&(), &mut vectorization);
        let widths = problem.resolve_float_widths(hw, &microkernel, &partitioning, vectorization);
        let resources = CubeResources {
            plane_width: microkernel.plane_width() as u32,
            shared_memory: microkernel.shared_memory(&item, partitioning.cells()),
        };
        let grid =
            StageExtractor::grid_for_contract(hw, partitioning.as_tile(), resources, contract)?;
        let compiled = partitioning.compiled_for(problem, None);
        let persistent = partitioning.shares_boxes();
        let reads = microkernel.reads(&item);
        let contract_meta = Box::new(ContractBindMeta {
            streaming_rhs: true,
            ..problem.base_bind_meta(
                &microkernel.statement(),
                item.kernel_elements(),
                MatmulRowsKind::Whole,
                &partitioning,
            )
        });
        let est_cube = partitioning.cube_space().space;
        let est_leaf = partitioning.leaf();
        let launch = problem.stage_launch(Scope::Cube, partitioning, resources, widths.out);
        let meta = StageBlueprintMeta {
            operand_widths: Some([widths.lhs, widths.rhs, widths.out]),
            cube_order: CubeOrder::RowMajor,
            compiled_partitioning: Some(compiled),
            bind_meta: Some(Box::new(StageBindMeta::Contract(contract_meta))),
            ..StageBlueprintMeta::default()
        };
        StageExtractor::new(stage).finalize_prepared_grid(
            hw,
            contract,
            include_estimate,
            grid,
            launch,
            &[],
            MicrokernelNode::Contract(ContractMicrokernel::CubeShuffle {
                microkernel: microkernel.resolved(),
                reads,
                persistent,
            }),
            meta,
            |grid, estimate| {
                estimate_shuffle_float(
                    problem,
                    &item,
                    &microkernel,
                    &est_cube,
                    &est_leaf,
                    grid,
                    estimate,
                );
            },
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "internal packed cube-shuffle preparer"
    )]
    fn prepare_direct_packed(
        hw: &Hardware,
        stage: &StagePlan,
        problem: &TiledContractProblem,
        packing: &Packing,
        settings: &CubeShuffleMatmulMicrokernelSettings,
        cubes_per_worker_count: Option<NonZeroUsize>,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        problem.check_outer_scales()?;
        let (read, packing, microkernel) = Self::resolve_packed(
            hw,
            problem,
            *packing,
            settings,
            cubes_per_worker_count.is_some(),
        )?;
        let problem: &TiledContractProblem = &read;
        let view = TiledView::new(problem, MatmulRowsKind::Whole)?;
        let item = view.work_item();
        let partitioning = place_shuffle_partitioning(
            &view,
            problem,
            &microkernel,
            1,
            cubes_per_worker_count,
            hw.workers(),
        )?;
        let mut widths = problem.resolve_packed_widths(hw, &packing, &partitioning);
        if microkernel.meet() == CubeMeet::InSlots {
            widths.out = Self::packed_in_slots_output_width(
                hw,
                problem,
                &partitioning,
                microkernel.box_columns(),
                None,
            );
        }
        let resources = CubeResources {
            plane_width: microkernel.plane_width() as u32,
            shared_memory: microkernel.shared_memory_for_output(
                hw,
                &item,
                partitioning.cells(),
                problem.elements.out,
                widths.out,
            ),
        };
        let grid =
            StageExtractor::grid_for_contract(hw, partitioning.as_tile(), resources, contract)?;
        partitioning.check_storage_tiles(
            problem,
            item.blocks.as_ref(),
            widths,
            MatmulOperands::all(BlockScales::Fields),
            &grid.launch.cube_count,
        )?;
        let compiled = partitioning.compiled_for(problem, item.blocks.as_ref());
        let persistent = partitioning.shares_boxes();
        let reads = microkernel.reads(&item);
        let contract_meta = Box::new(ContractBindMeta {
            streaming_rhs: true,
            ..problem.base_bind_meta(
                &microkernel.statement(),
                item.kernel_elements(),
                MatmulRowsKind::Whole,
                &partitioning,
            )
        });
        let est_rows = view.rows();
        let est_leaf = partitioning.leaf();
        let est_box_columns = partitioning.columns();
        let launch = problem.stage_launch(Scope::Cube, partitioning, resources, widths.out);
        let meta = StageBlueprintMeta {
            operand_widths: Some([widths.lhs, widths.rhs, widths.out]),
            cube_order: CubeOrder::RowMajor,
            compiled_partitioning: Some(compiled),
            bind_meta: Some(Box::new(StageBindMeta::Contract(contract_meta))),
            ..StageBlueprintMeta::default()
        };
        StageExtractor::new(stage).finalize_prepared_grid(
            hw,
            contract,
            include_estimate,
            grid,
            launch,
            &[],
            MicrokernelNode::Contract(ContractMicrokernel::CubeShuffle {
                microkernel: microkernel.resolved(),
                reads,
                persistent,
            }),
            meta,
            |grid, estimate| {
                estimate_shuffle_packed(
                    problem,
                    &packing,
                    &item,
                    &microkernel,
                    est_rows,
                    &est_leaf,
                    est_box_columns,
                    grid,
                    estimate,
                );
            },
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "internal region cube-shuffle preparer"
    )]
    fn prepare_region(
        hw: &Hardware,
        stage: &StagePlan,
        problem: &TiledContractProblem,
        settings: &CubeShuffleMatmulMicrokernelSettings,
        cubes_per_worker_count: Option<NonZeroUsize>,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        problem.check_epilogue_support(hw)?;
        problem.check_unindexed()?;
        problem.check_outer_scales()?;
        let Some(packing) = problem.rhs_packing() else {
            return Err(CUBE_SHUFFLE_REGION_PACKED_RHS_ONLY);
        };
        CubeStagedContractPreparer::check_non_tma_roles(
            problem.roles,
            packing.operand.tile_order(),
            problem.stored_tiles.rhs,
            problem.inputs.rhs.outer_spread,
        )?;
        let (read, packing, microkernel) = Self::resolve_packed(
            hw,
            problem,
            packing,
            settings,
            cubes_per_worker_count.is_some(),
        )?;
        let problem: &TiledContractProblem = &read;
        let view = TiledView::new(problem, MatmulRowsKind::Whole)?;
        let item = view.work_item();
        let roles = problem.roles.count();
        let partitioning = place_shuffle_partitioning(
            &view,
            problem,
            &microkernel,
            roles,
            cubes_per_worker_count,
            hw.workers(),
        )?;
        let (region_align, region_start, extra_smem) = problem.region_requirements();
        let mut widths = problem.resolve_packed_widths(hw, &packing, &partitioning);
        widths.out = CubeStagedContractPreparer::region_output_width(
            hw,
            problem,
            region_align,
            region_start,
            partitioning.columns() as usize,
        );
        let base_shared = match roles {
            1 => microkernel.shared_memory_for_output(
                hw,
                &item,
                partitioning.cells(),
                problem.elements.out,
                widths.out,
            ),
            r => microkernel.shared_memory_for_roles(&item, partitioning.cells(), r),
        };
        let resources = CubeResources {
            plane_width: microkernel.plane_width() as u32,
            shared_memory: base_shared.saturating_add(extra_smem),
        };
        let grid =
            StageExtractor::grid_for_contract(hw, partitioning.as_tile(), resources, contract)?;
        partitioning.check_storage_tiles(
            problem,
            item.blocks.as_ref(),
            widths,
            MatmulOperands::all(BlockScales::Fields),
            &grid.launch.cube_count,
        )?;
        let box_row_count = partitioning.rows() as usize;
        let box_col_count = partitioning.columns() as usize;
        problem.check_epilogue_prepared(box_col_count, &grid)?;

        let compiled = partitioning.compiled_for(problem, item.blocks.as_ref());
        let persistent = partitioning.shares_boxes();
        let reads = microkernel.reads(&item);
        let contract_meta = Box::new(ContractBindMeta {
            streaming_rhs: true,
            ..problem.base_bind_meta(
                &microkernel.statement(),
                item.kernel_elements(),
                MatmulRowsKind::Whole,
                &partitioning,
            )
        });
        let resolved = microkernel.resolved_for_roles(roles);
        let est_rows = view.rows();
        let est_leaf = partitioning.leaf();
        let est_box_columns = partitioning.columns();
        let node = problem.contract_node(
            (resolved, reads, persistent),
            |(microkernel, reads, persistent)| CubeRegionContractKind::Shuffle {
                microkernel,
                reads,
                persistent,
            },
            |(microkernel, reads, persistent)| ContractMicrokernel::CubeShuffle {
                microkernel,
                reads,
                persistent,
            },
            box_row_count,
            box_col_count,
        );
        let launch = StageLaunch {
            supports_sink: problem.epilogue_supports_sink(),
            ..problem.stage_launch(Scope::Cube, partitioning, resources, widths.out)
        };
        let meta = StageBlueprintMeta {
            operand_widths: Some([widths.lhs, widths.rhs, widths.out]),
            cube_order: CubeOrder::RowMajor,
            supports_region_handoff: true,
            compiled_partitioning: Some(compiled),
            bind_meta: Some(Box::new(StageBindMeta::Contract(contract_meta))),
            ..StageBlueprintMeta::default()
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
            |grid, estimate| {
                estimate_shuffle_packed(
                    problem,
                    &packing,
                    &item,
                    &microkernel,
                    est_rows,
                    &est_leaf,
                    est_box_columns,
                    grid,
                    estimate,
                );
                let Some(staging) = estimate.staging.as_mut() else {
                    return;
                };
                scale_shuffle_roles_estimate(staging, roles, microkernel.meet());
                if let Some(epilogue) = problem.epilogue {
                    RegionEpilogueExtractor::adjust_shuffle_write_estimate(
                        &epilogue,
                        staging,
                        problem.region_estimate_shape(box_row_count, box_col_count),
                    );
                }
            },
        )
    }
}

fn scale_shuffle_roles_estimate(staging: &mut CubeStaging, roles: usize, meet: CubeMeet) {
    if roles <= 1 {
        return;
    }
    let roles_u64 = roles as u64;
    let pass_scale = match roles == 2 && meet == CubeMeet::InSlots {
        true => 1,
        false => roles_u64,
    };
    staging.operations *= roles_u64 as f64;
    staging.stages *= pass_scale;
    staging.drain_atomics *= roles_u64;
    if let [lhs, rhs] = staging.reads.as_mut_slice() {
        lhs.bytes *= pass_scale;
        rhs.bytes *= roles_u64;
        rhs.operand_bytes = rhs
            .operand_bytes
            .map(|total| total.saturating_mul(roles_u64));
    }
}

fn place_shuffle_partitioning(
    view: &TiledView<'_>,
    problem: &TiledContractProblem,
    microkernel: &CubeShuffleMatmulMicrokernel,
    roles: usize,
    cubes_per_worker_count: Option<NonZeroUsize>,
    workers: Option<u32>,
) -> Result<TiledPartitioning, Decline> {
    let columns = microkernel.column_dimension();
    let pair = microkernel.row_dimension().map(|rows| [columns, rows]);
    let single = [columns];
    let cube_dimensions = pair.as_ref().map_or(&single[..], |p| &p[..]);
    let tiling = match roles {
        1 => microkernel.statement().tiling,
        r => microkernel.statement_for_roles(r).tiling,
    };
    match (
        cubes_per_worker_count,
        workers.and_then(|w| NonZeroUsize::new(w as usize)),
    ) {
        (Some(_), _) if !view.distributed_batch_dimensions().is_empty() => {
            Err(CUBE_SHUFFLE_CAPPED_BATCHED)
        }
        (Some(_), None) => Err(CUBE_SHUFFLE_PERSISTENT_UNSIZED),
        (Some(per), Some(workers)) => {
            let boxes = problem.n.div_ceil(microkernel.box_columns()).max(1);
            let cubes = per.get().saturating_mul(workers.get()).min(boxes);
            Ok(view.persistent_partitioning(
                tiling,
                cube_dimensions,
                NonZeroUsize::new(cubes).expect("at least one box"),
            ))
        }
        (None, _) => Ok(view.partitioning(tiling, cube_dimensions, CubeOrder::RowMajor)),
    }
}

fn estimate_shuffle_float(
    problem: &TiledContractProblem,
    item: &MatmulWorkItem,
    microkernel: &CubeShuffleMatmulMicrokernel,
    cube: &cubecl::tile::Space,
    leaf: &cubecl::tile::Space,
    grid: &Grid,
    estimate: &mut KernelEstimate,
) {
    let [rows, columns, k] = [M, N, K].map(|dim| cube.extent(dim) as u64);
    let groups = columns / leaf.extent(N) as u64;
    let planes_along_k = microkernel.planes_along_k().get() as u64;
    let k_per_stage = microkernel.step_depth(leaf) as u64 * planes_along_k;
    let totals = problem.operand_bytes();
    let stream = |operand: MatmulOperand, elements: u64, run: u64| {
        let size = item.elements.get(operand).size() as u64;
        GlobalStream {
            bytes: elements * size,
            run_bytes: (run * size) as usize,
            operand_bytes: Some(totals.get(operand)),
        }
    };
    let (rhs_run, out_run) = match item.layouts.rhs {
        MatmulLayout::Row => (columns, columns),
        _ => (k, 1),
    };
    estimate.staging = Some(CubeStaging {
        shared_reads: 0,
        shared_writes: 0,
        operations: 2.0 * (rows * columns * k) as f64,
        reads: vec![
            stream(MatmulOperand::Lhs, groups * rows * k, k),
            stream(MatmulOperand::Rhs, k * columns, rhs_run),
        ],
        writes: vec![stream(MatmulOperand::Out, rows * columns, out_run)],
        stages: k.div_ceil(k_per_stage),
        slot_count: 1,
        pipelining: Pipelining::SINGLE,
        engine: CopyEngine::Units,
        fill: MoveFill::AsStored,
        drain_atomics: match microkernel.meet() {
            CubeMeet::Atomic => planes_along_k * rows * columns,
            CubeMeet::InSlots => 0,
        },
    });
    microkernel.estimate(item, &(), grid.planes(), estimate);
}

#[allow(
    clippy::too_many_arguments,
    reason = "analytical packed cube-shuffle staging estimate"
)]
fn estimate_shuffle_packed(
    problem: &TiledContractProblem,
    packing: &Packing,
    item: &MatmulWorkItem,
    microkernel: &CubeShuffleMatmulMicrokernel,
    rows_count: usize,
    leaf: &cubecl::tile::Space,
    box_columns: u64,
    grid: &Grid,
    estimate: &mut KernelEstimate,
) {
    let [rows, k] = [rows_count as u64, problem.k as u64];
    let planes = microkernel.planes_along_k().get() as u64;
    let step_k = (microkernel.step_depth(leaf) as u64 * planes).max(1);
    let cubes = grid.cubes().expect("a static grid").max(1);
    let columns = (problem.n as u64).div_ceil(cubes);
    let box_cols = box_columns.max(1);
    let walks = (problem.n as u64).div_ceil(box_cols).div_ceil(cubes);
    let groups = columns.div_ceil(microkernel.columns() as u64);
    let size = |operand: MatmulOperand| item.elements.get(operand).size() as u64;
    let lhs_row_bytes = problem.inputs.lhs.bytes(k as usize) as u64;
    let totals = problem.operand_bytes();
    let rhs = totals.rhs / cubes;
    let rhs_run = packing.bytes(k as usize);
    let out = totals.out.div_ceil(cubes);
    estimate.staging = Some(CubeStaging {
        shared_reads: 0,
        shared_writes: 0,
        operations: 2.0 * (rows * columns * k) as f64,
        reads: vec![
            GlobalStream {
                bytes: groups * rows * lhs_row_bytes,
                run_bytes: lhs_row_bytes as usize,
                operand_bytes: Some(totals.lhs),
            },
            GlobalStream {
                bytes: rhs,
                run_bytes: rhs_run,
                operand_bytes: Some(totals.rhs),
            },
        ],
        writes: vec![GlobalStream {
            bytes: out,
            run_bytes: (box_cols * size(MatmulOperand::Out)) as usize,
            operand_bytes: Some(totals.out),
        }],
        stages: k.div_ceil(step_k) * walks,
        slot_count: 1,
        pipelining: Pipelining::SINGLE,
        engine: CopyEngine::Units,
        fill: MoveFill::AsStored,
        drain_atomics: match microkernel.meet() {
            CubeMeet::Atomic => planes * rows * columns,
            CubeMeet::InSlots => 0,
        },
    });
    microkernel.estimate(item, &(), grid.planes(), estimate);
}
