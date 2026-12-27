//! Plane-scope tiled contraction preparer ([`PlaneContractPreparer`]) and shared packed-plane
//! placement ([`PlaneShufflePackedPlacement`]).

use core::num::NonZeroUsize;

use cubecl::tile::Dimension;
use cubecl::tile::launch::{CopyEngine, Decline, MoveFill, Vectorization};
use cubecl::tile::space::{CubeOrder, PlaneOrder};
use cubecl::tile::stage::Pipelining;
use cubek_microkernel::matmul::plane::{
    PlaneShuffleMatmulMicrokernel, PlaneShuffleMatmulMicrokernelSettings,
};
use cubek_microkernel::matmul::{
    MatmulMicrokernel, MatmulOperand, MatmulOperands, MatmulOutputWrite, MatmulRowsKind,
};
use cubek_std::Hardware;
use cubek_std::layout::BindingOrder;
use cubek_std::layout::stored::{BlockScales, Packing};
use cubek_std::matmul_dimensions::{K, M, N, blocked};
use cubek_std::microkernel::{CubeStaging, GlobalStream, KernelEstimate, Microkernel};
use cubek_std::routine::{CubeResources, Grid};
use cubek_std::scope::Scope;
use cubek_std::selector::divisor_at_most;
use cubek_std::sink::SinkContract;

use super::specs::{
    MATMUL_STREAMED_INPUT_FLOAT, TILED_CONTRACT_UNSUPPORTED, TiledContractProblem,
    TiledContractSpecs, TiledView,
};
use crate::launch::contract_meta::ContractBindMeta;
use crate::planning::{ContractMicrokernel, MicrokernelNode, StagePlan};
use crate::prepare::extract::{StageBlueprintMeta, StageExtractor, StageLaunch};
use crate::prepare::stage::PreparedStage;
use crate::settings::PlaneShuffleContractSettings;

/// Declined when a capped persistent launch is requested against a float rhs.
pub const PLANE_SHUFFLE_PERSISTENT_FLOAT: Decline = Decline::Unserved {
    why: "a plane shuffle's launch is capped only against a packed rhs, whose planes walk one \
          dimension of columns",
};

/// Declined when a capped persistent launch is requested on a batched product.
pub const PLANE_SHUFFLE_PERSISTENT_BATCHED: Decline = Decline::Unserved {
    why: "a plane shuffle's capped launch walks one dimension of columns, not batches beside them",
};

/// Declined when an rhs packed along `N` requires a wider output vector than the device or buffer
/// admits.
pub const PLANE_SHUFFLE_PACKED_ROWS_WIDER_THAN_OUTPUT: Decline = Decline::Unserved {
    why: "the plane shuffle writes the values one word of a rhs packed along `N` holds in one \
          vector, wider than the device or the output's buffer takes",
};

/// Declined when a capped persistent launch is requested on a device that does not report workers.
pub const PLANE_SHUFFLE_PERSISTENT_UNSIZED: Decline = Decline::Unserved {
    why: "a plane shuffle's launch is capped at planes a compute unit, and the device does \
          not say how many compute units it has",
};

/// Packed-plane placement shared between [`PlaneContractPreparer`] and plane tile-cast preparation.
#[derive(Debug, Clone, Copy)]
pub struct PlaneShufflePackedPlacement {
    /// Selected plane-shuffle microkernel.
    pub microkernel: PlaneShuffleMatmulMicrokernel,
    /// Dimension along which columns are cut.
    pub columns: Dimension,
    /// Planes placed side by side along `columns` per cube.
    pub planes: usize,
}

impl PlaneShufflePackedPlacement {
    /// Computes the packed-plane placement for `problem` on `hw`.
    ///
    /// # Errors
    ///
    /// Returns [`MATMUL_STREAMED_INPUT_FLOAT`] when `problem`'s rhs is not packed, or declines
    /// from read closure or microkernel selection.
    pub fn new(
        hw: &Hardware,
        problem: &TiledContractProblem,
        microkernel_settings: &PlaneShuffleMatmulMicrokernelSettings,
        planes_target: NonZeroUsize,
    ) -> Result<Self, Decline> {
        if problem.inputs.rhs.packing().is_none() {
            return Err(MATMUL_STREAMED_INPUT_FLOAT);
        }
        let view = TiledView::new(problem, MatmulRowsKind::Whole)?;
        view.check_reads(hw)?;
        let microkernel =
            PlaneShuffleMatmulMicrokernel::best(hw, &view.work_item(), microkernel_settings)?;
        let (columns, _) = microkernel.column_cut();
        let runs = problem.n / (microkernel.columns() * microkernel.groups_along_n());
        let planes = divisor_at_most(
            runs,
            planes_target
                .get()
                .min(hw.strip_budget(microkernel.plane_width())),
        );
        Ok(Self {
            microkernel,
            columns,
            planes,
        })
    }
}

/// Prepares plane-scope shuffle contractions (`PlaneShuffleContractSettings`).
pub struct PlaneContractPreparer;

impl PlaneContractPreparer {
    /// Purely prepares a plane-scope shuffle contraction `stage` on `hw` under `settings`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when the stage carries an unsupported epilogue, multi-role weights,
    /// persistent caps on float/batched/unsized devices, or hardware/grid/sink refusals.
    pub fn prepare(
        hw: &Hardware,
        stage: &StagePlan,
        specs: &TiledContractSpecs,
        settings: &PlaneShuffleContractSettings,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        if specs.epilogue.is_some() {
            return Err(TILED_CONTRACT_UNSUPPORTED);
        }
        let problem = specs.resolve(hw, contract)?;
        problem.check_single_role()?;
        match problem.inputs.rhs.packing() {
            Some(packing) => Self::prepare_packed(
                hw,
                stage,
                &problem,
                &packing,
                settings,
                contract,
                include_estimate,
            ),
            None => Self::prepare_float(hw, stage, &problem, settings, contract, include_estimate),
        }
    }
}

impl PlaneContractPreparer {
    fn prepare_float(
        hw: &Hardware,
        stage: &StagePlan,
        problem: &TiledContractProblem,
        settings: &PlaneShuffleContractSettings,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        problem.check_plain()?;
        if settings.planes_per_worker_count.is_some() {
            return Err(PLANE_SHUFFLE_PERSISTENT_FLOAT);
        }
        let view = TiledView::new(problem, MatmulRowsKind::Whole)?;
        let item = view.work_item();
        let microkernel = PlaneShuffleMatmulMicrokernel::best(hw, &item, &settings.microkernel)?;
        let runs = problem
            .n
            .div_ceil(microkernel.columns() * microkernel.groups_along_n());
        let planes = divisor_at_most(runs, settings.plane_count.get());
        let partitioning = view.plane_partitioning(
            microkernel.statement().tiling,
            &[M, N],
            PlaneOrder::new(&[(N, planes)], CubeOrder::RowMajor),
        );
        let mut vectorization = Vectorization::new();
        microkernel.vectorize(&(), &mut vectorization);
        let widths = problem.resolve_float_widths(hw, &microkernel, &partitioning, vectorization);
        let resources = CubeResources {
            plane_width: microkernel.plane_width() as u32,
            shared_memory: 0,
        };
        let grid = Grid::new(hw, partitioning.as_tile(), resources)?;
        let compiled = partitioning.kernel_compiling(&problem.compiled_dims(None));
        let est_cube = partitioning.cube_space().space;
        let est_leaf = partitioning.leaf();
        let statement = microkernel.statement();
        let masks_out = microkernel.output_write(problem.layouts.out) == MatmulOutputWrite::Masked;
        let contract_meta = Box::new(ContractBindMeta {
            fill_engine: CopyEngine::Units,
            orders: statement.orders,
            block_scales: MatmulOperands::all(BlockScales::Fields),
            tma_block_scales: statement.block_scales,
            outer_scale: statement.outer_scale,
            planned_space: statement.planned_space,
            decoded_stage: statement.decoded_stage,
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
            scope: Scope::Plane,
            partitioning: partitioning.into_tile(),
            resources,
            lane_count: widths.out,
            output_element_count: problem.output_element_count(),
            out_elem_size_bytes: problem.elements.out.size(),
            supports_sink: true,
            workspace_layout: None,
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
            MicrokernelNode::Contract(ContractMicrokernel::PlaneShuffle(Box::new(microkernel))),
            meta,
            |grid, estimate| {
                estimate_plane_float(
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
        reason = "internal packed plane-shuffle preparer"
    )]
    fn prepare_packed(
        hw: &Hardware,
        stage: &StagePlan,
        problem: &TiledContractProblem,
        packing: &Packing,
        settings: &PlaneShuffleContractSettings,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        problem.check_outer_scales()?;
        let stated_item = TiledView::new(problem, MatmulRowsKind::Whole)?.work_item();
        let planning =
            PlaneShuffleMatmulMicrokernel::best(hw, &stated_item, &settings.microkernel)?;
        let read = problem.read_as(planning.statement().planned_space);
        let problem: &TiledContractProblem = &read;
        let packing = problem.inputs.rhs.packing().unwrap_or(*packing);
        let PlaneShufflePackedPlacement {
            microkernel,
            columns,
            planes,
        } = PlaneShufflePackedPlacement::new(
            hw,
            problem,
            &settings.microkernel,
            settings.plane_count,
        )?;
        let view = TiledView::new(problem, MatmulRowsKind::Whole)?;
        if settings.planes_per_worker_count.is_some()
            && !view.distributed_batch_dimensions().is_empty()
        {
            return Err(PLANE_SHUFFLE_PERSISTENT_BATCHED);
        }
        let order = PlaneOrder::new(&[(columns, planes)], CubeOrder::RowMajor);
        let order = match (settings.planes_per_worker_count, hw.workers()) {
            (Some(per), Some(workers)) => {
                order.capped((per.get() * workers as usize).div_ceil(planes))
            }
            (Some(_), None) => return Err(PLANE_SHUFFLE_PERSISTENT_UNSIZED),
            (None, _) => order,
        };
        let partitioning =
            view.plane_partitioning(microkernel.statement().tiling, &[columns], order);
        let widths = problem.resolve_packed_widths(hw, &packing, &partitioning);
        if packing.operand.lined() == N && widths.out != packing.operand.read(N) {
            return Err(PLANE_SHUFFLE_PACKED_ROWS_WIDER_THAN_OUTPUT);
        }
        let resources = CubeResources {
            plane_width: microkernel.plane_width() as u32,
            shared_memory: 0,
        };
        let grid = Grid::new(hw, partitioning.as_tile(), resources)?;
        let blocks = view.blocks();
        partitioning.check_storage_tiles(
            problem,
            blocks.as_ref(),
            widths,
            MatmulOperands::all(BlockScales::Fields),
            &grid.launch.cube_count,
        )?;
        let compiled = partitioning.kernel_compiling(&problem.compiled_dims(blocks.as_ref()));
        let item = view.work_item();
        let est_rows = view.rows();
        let est_leaf = partitioning.leaf();
        let est_box_columns = partitioning.columns();
        let statement = microkernel.statement();
        let masks_out = microkernel.output_write(problem.layouts.out) == MatmulOutputWrite::Masked;
        let contract_meta = Box::new(ContractBindMeta {
            fill_engine: CopyEngine::Units,
            orders: statement.orders,
            block_scales: MatmulOperands::all(BlockScales::Fields),
            tma_block_scales: statement.block_scales,
            outer_scale: statement.outer_scale,
            planned_space: statement.planned_space,
            decoded_stage: statement.decoded_stage,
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
            scope: Scope::Plane,
            partitioning: partitioning.into_tile(),
            resources,
            lane_count: widths.out,
            output_element_count: problem.output_element_count(),
            out_elem_size_bytes: problem.elements.out.size(),
            supports_sink: true,
            workspace_layout: None,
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
            MicrokernelNode::Contract(ContractMicrokernel::PlaneShuffle(Box::new(microkernel))),
            meta,
            |grid, estimate| {
                estimate_plane_packed(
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
}

fn estimate_plane_float(
    problem: &TiledContractProblem,
    item: &cubek_microkernel::matmul::MatmulWorkItem,
    microkernel: &PlaneShuffleMatmulMicrokernel,
    cube: &cubecl::tile::Space,
    leaf: &cubecl::tile::Space,
    grid: &Grid,
    estimate: &mut KernelEstimate,
) {
    let [rows, columns, k] = [M, N, K].map(|dim| cube.extent(dim) as u64);
    let groups = columns / leaf.extent(N) as u64;
    let k_per_stage = leaf.extent(K) * microkernel.units_along_k();
    let totals = problem.operand_bytes();
    let stream = |operand: MatmulOperand, elements: u64, run: u64| {
        let size = item.elements.get(operand).size() as u64;
        GlobalStream {
            bytes: elements * size,
            run_bytes: (run * size) as usize,
            operand_bytes: Some(totals.get(operand)),
        }
    };
    let rhs_run = match microkernel.statement().orders.rhs {
        BindingOrder::InBufferOrder => k,
        BindingOrder::Stated => columns / grid.planes().count as u64,
    };
    estimate.staging = Some(CubeStaging {
        shared_reads: 0,
        shared_writes: 0,
        operations: 2.0 * (rows * columns * k) as f64,
        reads: vec![
            stream(MatmulOperand::Lhs, groups * rows * k, k),
            stream(MatmulOperand::Rhs, k * columns, rhs_run),
        ],
        writes: vec![stream(MatmulOperand::Out, rows * columns, columns)],
        stages: k.div_ceil(k_per_stage as u64),
        slot_count: 1,
        pipelining: Pipelining::SINGLE,
        engine: CopyEngine::Units,
        fill: MoveFill::AsStored,
        drain_atomics: 0,
    });
    microkernel.estimate(item, &(), grid.planes(), estimate);
}

#[allow(
    clippy::too_many_arguments,
    reason = "analytical packed plane-shuffle staging estimate"
)]
fn estimate_plane_packed(
    problem: &TiledContractProblem,
    packing: &Packing,
    item: &cubek_microkernel::matmul::MatmulWorkItem,
    microkernel: &PlaneShuffleMatmulMicrokernel,
    rows_count: usize,
    leaf: &cubecl::tile::Space,
    box_columns: u64,
    grid: &Grid,
    estimate: &mut KernelEstimate,
) {
    let [rows, k] = [rows_count as u64, problem.k as u64];
    let (blocks, inside) = blocked(K);
    let step_k = (leaf.extent(blocks) * leaf.extent(inside) * microkernel.units_along_k()) as u64;
    let boxes = (problem.n as u64).div_ceil(box_columns.max(1));
    let walks = grid.cubes().map_or(1, |cubes| boxes.div_ceil(cubes.max(1)));
    let columns = box_columns * walks;
    let plane_columns = (microkernel.columns() * microkernel.groups_along_n()) as u64;
    let groups = columns / plane_columns;
    let size = |operand: MatmulOperand| item.elements.get(operand).size() as u64;
    let lhs_row_bytes = problem.inputs.lhs.bytes(k as usize) as u64;
    let rhs = packing.bytes(k as usize * columns as usize) as u64;
    let totals = problem.operand_bytes();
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
                run_bytes: (rhs / columns.max(1)) as usize,
                operand_bytes: Some(totals.rhs),
            },
        ],
        writes: vec![GlobalStream {
            bytes: rows * columns * size(MatmulOperand::Out),
            run_bytes: (box_columns * size(MatmulOperand::Out)) as usize,
            operand_bytes: Some(totals.out),
        }],
        stages: k.div_ceil(step_k) * walks,
        slot_count: 1,
        pipelining: Pipelining::SINGLE,
        engine: CopyEngine::Units,
        fill: MoveFill::AsStored,
        drain_atomics: 0,
    });
    microkernel.estimate(item, &(), grid.planes(), estimate);
}
