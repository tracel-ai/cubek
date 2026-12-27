//! Unit-scope tiled contraction preparer ([`UnitContractPreparer`]) for register-blocked and
//! whole-`K` unit contractions.

use core::num::NonZeroUsize;

use cubecl::tile::launch::{CopyEngine, Decline, MoveFill, VectorRequirement, Vectorization};
use cubecl::tile::space::{CubeOrder, PlaneOrder};
use cubecl::tile::stage::Pipelining;
use cubecl::tile::{BaseRegion, Space, VectorRegion};
use cubek_microkernel::matmul::cube::MatmulPlaneLayout;
use cubek_microkernel::matmul::unit::{
    UnitRegistersMatmulMicrokernel, UnitRegistersMatmulMicrokernelSettings,
};
use cubek_microkernel::matmul::{
    MatmulDimensions, MatmulLayout, MatmulMicrokernel, MatmulOperand, MatmulOperands,
    MatmulOutputWrite, MatmulRowsKind, MatmulStagingCount, MatmulWorkItem,
};
use cubek_std::Hardware;
use cubek_std::layout::BindingOrder;
use cubek_std::layout::stored::BlockScales;
use cubek_std::matmul_dimensions::{K, M, N};
use cubek_std::microkernel::{KernelEstimate, Microkernel};
use cubek_std::routine::{CubeResources, Grid};
use cubek_std::scope::Scope;
use cubek_std::selector::divisor_at_most;
use cubek_std::sink::SinkContract;

use super::specs::{
    MATMUL_GROUPED_ROWS_UNREAD, TILED_CONTRACT_UNSUPPORTED, TiledContractProblem,
    TiledContractSpecs, TiledView,
};
use crate::launch::contract_meta::ContractBindMeta;
use crate::planning::{ContractMicrokernel, MicrokernelNode, StagePlan};
use crate::prepare::extract::{StageBlueprintMeta, StageExtractor, StageLaunch};
use crate::prepare::stage::PreparedStage;
use crate::settings::UnitContractSettings;

/// Prepares unit-scope tiled contractions (`UnitRegisters` and `UnitWholeK`).
pub struct UnitContractPreparer;

impl UnitContractPreparer {
    /// Purely prepares a unit-scope tiled contraction `stage` on `hw` under `settings`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when the stage carries an unsupported epilogue, packed/multi-role/
    /// indexed inputs, or when the microkernel, grid, or sink contract declines on `hw`.
    pub fn prepare(
        hw: &Hardware,
        stage: &StagePlan,
        specs: &TiledContractSpecs,
        settings: &UnitContractSettings,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        if specs.epilogue.is_some() {
            return Err(TILED_CONTRACT_UNSUPPORTED);
        }
        let problem = specs.resolve(hw, contract)?;
        match *settings {
            UnitContractSettings::Registers {
                microkernel,
                planes,
                blocks_per_plane_count,
                cube_order,
            } => Self::prepare_registers(
                hw,
                stage,
                &problem,
                microkernel,
                planes,
                blocks_per_plane_count,
                cube_order,
                contract,
                include_estimate,
            ),
            UnitContractSettings::WholeK {
                block_col_count,
                block_depth_count,
                plane_count,
                blocks_per_plane_count,
            } => Self::prepare_whole_k(
                hw,
                stage,
                &problem,
                block_col_count,
                block_depth_count,
                plane_count,
                blocks_per_plane_count,
                contract,
                include_estimate,
            ),
        }
    }
}

impl UnitContractPreparer {
    #[allow(
        clippy::too_many_arguments,
        reason = "forwards unpacked UnitContractSettings::Registers knobs directly to preparation"
    )]
    fn prepare_registers(
        hw: &Hardware,
        stage: &StagePlan,
        problem: &TiledContractProblem,
        microkernel_settings: UnitRegistersMatmulMicrokernelSettings,
        planes: MatmulPlaneLayout,
        blocks_per_plane_count: NonZeroUsize,
        cube_order: CubeOrder,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        problem.check_plain()?;
        problem.check_single_role()?;
        if problem.grouped_rows().is_some() {
            return Err(MATMUL_GROUPED_ROWS_UNREAD);
        }
        let view = TiledView::new(problem, MatmulRowsKind::Tiled)?;
        let item = view.work_item();
        let initial = UnitRegistersMatmulMicrokernel::best(hw, &item, &microkernel_settings)?;
        let region = BaseRegion::new(
            &unit_vector_region(hw, problem, &view.space(), &initial),
            initial.region(),
        );
        let counted = UnitRegistersMatmulMicrokernelSettings {
            rows: NonZeroUsize::new(region.along(M)).expect("region reaches at least one row"),
            columns: NonZeroUsize::new(region.along(N))
                .expect("region reaches at least one column"),
            depth: NonZeroUsize::new(region.along(K)).expect("region reaches at least one k"),
        };
        let microkernel = UnitRegistersMatmulMicrokernel::best(hw, &item, &counted)?;
        let plane_width = unit_plane_width(hw, planes.count());
        let blocks_per_plane = fitted_blocks_per_plane(
            counted.columns.get(),
            blocks_per_plane_count.get(),
            problem.n,
            plane_width,
        );
        let partitioning = view.plane_partitioning(
            microkernel
                .statement()
                .tiling
                .units_distributed(N, blocks_per_plane),
            &[M, N],
            PlaneOrder::new(&planes.counts(), cube_order),
        );
        let resources = CubeResources {
            plane_width,
            shared_memory: 0,
        };
        let grid = Grid::new(hw, partitioning.as_tile(), resources)?;
        let mut vectorization = Vectorization::new();
        microkernel.vectorize(&(), &mut vectorization);
        let widths = problem.resolve_float_widths(hw, &microkernel, &partitioning, vectorization);
        let compiled = partitioning.kernel_compiling(&problem.compiled_dims(None));
        let est_cube = partitioning.cube_space().space;
        let est_block = partitioning.leaf();
        let est_blocks_per_plane = partitioning
            .distributed(N)
            .expect("unit registers distributes blocks to a plane's units");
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
            streaming_rhs: false,
            roles: problem.roles,
            rows_kind: MatmulRowsKind::Tiled,
            overhangs_output: partitioning.overhangs_output(),
            box_row_count: partitioning.rows() as usize,
            box_col_count: partitioning.columns() as usize,
            box_k_count: partitioning.k_run() as usize,
            registers_per_unit_count: None,
            ring_held_in_registers: false,
            distributed_batches: partitioning.batch_dimensions().to_vec(),
        });
        let launch = StageLaunch {
            scope: Scope::Unit,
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
            cube_order,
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
            MicrokernelNode::Contract(ContractMicrokernel::UnitRegisters(microkernel)),
            meta,
            |grid, estimate| {
                estimate_unit_registers(
                    problem,
                    &item,
                    &microkernel,
                    &est_cube,
                    &est_block,
                    est_blocks_per_plane,
                    grid,
                    estimate,
                );
            },
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "forwards unpacked UnitContractSettings::WholeK knobs directly to preparation"
    )]
    fn prepare_whole_k(
        hw: &Hardware,
        stage: &StagePlan,
        problem: &TiledContractProblem,
        block_column_count: NonZeroUsize,
        block_depth_count: NonZeroUsize,
        plane_count: NonZeroUsize,
        blocks_per_plane_count: NonZeroUsize,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        problem.check_plain()?;
        problem.check_single_role()?;
        problem.check_unindexed()?;
        let view = TiledView::new(problem, MatmulRowsKind::Whole)?;
        let item = view.work_item();
        let mk_settings = whole_k_microkernel_settings(
            hw,
            &item,
            block_column_count.get(),
            block_depth_count.get(),
        );
        let microkernel = UnitRegistersMatmulMicrokernel::best(hw, &item, &mk_settings)?;
        let planes = plane_count.get();
        let plane_width = unit_plane_width(hw, planes);
        let partitioning = view.plane_partitioning(
            microkernel
                .statement()
                .tiling
                .units_distributed(N, blocks_per_plane_count.get()),
            &[M, N],
            PlaneOrder::new(&[(N, planes)], CubeOrder::RowMajor),
        );
        let mut vectorization = Vectorization::new();
        microkernel.vectorize(&(), &mut vectorization);
        let widths = problem.resolve_float_widths(hw, &microkernel, &partitioning, vectorization);
        let resources = CubeResources {
            plane_width,
            shared_memory: 0,
        };
        let grid = Grid::new(hw, partitioning.as_tile(), resources)?;
        let compiled = partitioning.kernel_compiling(&problem.compiled_dims(None));
        let est_cube = partitioning.cube_space().space;
        let est_block = partitioning.leaf();
        let est_blocks_per_plane = partitioning
            .distributed(N)
            .expect("unit whole-k distributes blocks to a plane's units");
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
            streaming_rhs: false,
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
            scope: Scope::Unit,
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
            MicrokernelNode::Contract(ContractMicrokernel::UnitWholeK(microkernel)),
            meta,
            |grid, estimate| {
                estimate_unit_whole_k(
                    problem,
                    &item,
                    &microkernel,
                    &est_cube,
                    &est_block,
                    est_blocks_per_plane,
                    grid,
                    estimate,
                );
            },
        )
    }
}

fn unit_plane_width(hw: &Hardware, planes: usize) -> u32 {
    (hw.properties.hardware.max_units_per_cube / planes as u32)
        .min(hw.dispatch_plane_size())
        .max(1)
}

fn fitted_blocks_per_plane(columns: usize, setting: usize, n: usize, plane_width: u32) -> usize {
    match plane_width == 1 && n.is_multiple_of(columns) {
        true => divisor_at_most(n / columns, setting),
        false => setting,
    }
}

fn unit_vector_region(
    hw: &Hardware,
    problem: &TiledContractProblem,
    space: &Space,
    microkernel: &UnitRegistersMatmulMicrokernel,
) -> VectorRegion {
    let orders = microkernel.statement().orders;
    let mut vectorization = Vectorization::new();
    problem.require_reads(orders, &mut vectorization);
    vectorization.require(microkernel.lined());
    for operand in MatmulOperand::ALL {
        vectorization.require(VectorRequirement::masked(
            operand,
            space,
            MatmulDimensions::MNK.of(orders.innermost(operand)),
        ));
    }
    VectorRegion::new(MatmulOperand::INPUTS.map(|input| {
        let read = vectorization.width(input, |operand| {
            hw.register_values(problem.elements.get(operand))
        });
        Space::new(&[(MatmulDimensions::MNK.of(orders.innermost(input)), read)])
    }))
}

fn whole_k_microkernel_settings(
    hw: &Hardware,
    item: &MatmulWorkItem,
    block_columns: usize,
    block_depth: usize,
) -> UnitRegistersMatmulMicrokernelSettings {
    let vector = hw.vector_ceiling(item.elements.rhs);
    let (columns, depth) = match item.layouts.rhs {
        MatmulLayout::Col => (block_columns, block_depth * vector),
        MatmulLayout::Row | MatmulLayout::Strided => (block_columns * vector, block_depth),
    };
    UnitRegistersMatmulMicrokernelSettings {
        rows: NonZeroUsize::MIN,
        columns: NonZeroUsize::new(columns).expect("columns is positive"),
        depth: NonZeroUsize::new(depth).expect("depth is positive"),
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "analytical unit-registers staging estimate"
)]
fn estimate_unit_registers(
    problem: &TiledContractProblem,
    item: &MatmulWorkItem,
    microkernel: &UnitRegistersMatmulMicrokernel,
    cube: &Space,
    block: &Space,
    blocks_per_plane: usize,
    grid: &Grid,
    estimate: &mut KernelEstimate,
) {
    let plane_row = block.extent(N) * blocks_per_plane;
    let staging = MatmulStagingCount {
        depth: block.extent(K),
        slot_count: 1,
        pipelining: Pipelining::SINGLE,
        engine: CopyEngine::Units,
        fill: MoveFill::AsStored,
        runs: MatmulOperands {
            lhs: cube.extent(K),
            rhs: plane_row,
            out: plane_row,
        },
        readers: MatmulOperands {
            lhs: (cube.extent(N) / block.extent(N)) as u64,
            rhs: (cube.extent(M) / block.extent(M)) as u64,
            out: 1,
        },
        drain_atomics: 0,
        operand_bytes: problem.operand_bytes().map(|_, bytes| Some(bytes)),
    };
    estimate.staging = Some(staging.staging(item, cube));
    microkernel.estimate(item, &(), grid.planes(), estimate);
}

#[allow(
    clippy::too_many_arguments,
    reason = "analytical unit-whole-k staging estimate"
)]
fn estimate_unit_whole_k(
    problem: &TiledContractProblem,
    item: &MatmulWorkItem,
    microkernel: &UnitRegistersMatmulMicrokernel,
    cube: &Space,
    block: &Space,
    blocks_per_plane: usize,
    grid: &Grid,
    estimate: &mut KernelEstimate,
) {
    let plane_row = block.extent(N) * blocks_per_plane;
    let rhs_run = match microkernel.statement().orders.rhs {
        BindingOrder::InBufferOrder => cube.extent(K),
        BindingOrder::Stated => plane_row,
    };
    let staging = MatmulStagingCount {
        depth: block.extent(K),
        slot_count: 1,
        pipelining: Pipelining::SINGLE,
        engine: CopyEngine::Units,
        fill: MoveFill::AsStored,
        runs: MatmulOperands {
            lhs: cube.extent(K),
            rhs: rhs_run,
            out: plane_row,
        },
        readers: MatmulOperands {
            lhs: (cube.extent(N) / block.extent(N)) as u64,
            rhs: 1,
            out: 1,
        },
        drain_atomics: 0,
        operand_bytes: problem.operand_bytes().map(|_, bytes| Some(bytes)),
    };
    estimate.staging = Some(staging.staging(item, cube));
    microkernel.estimate(item, &(), grid.planes(), estimate);
}
