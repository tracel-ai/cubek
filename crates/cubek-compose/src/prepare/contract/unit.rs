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
use cubek_std::matmul_dimensions::{K, M, N};
use cubek_std::microkernel::{KernelEstimate, Microkernel};
use cubek_std::routine::{CubeResources, Grid};
use cubek_std::scope::Scope;
use cubek_std::selector::divisor_at_most;
use cubek_std::sink::SinkContract;

use super::cube_staged::CubeStagedContractPreparer;
use super::specs::{MATMUL_GROUPED_ROWS_UNREAD, TiledContractProblem, TiledContractSpecs};
use super::tiled_partitioning::TiledPartitioning;
use super::tiled_view::TiledView;
use crate::launch::bind_meta::StageBindMeta;
use crate::planning::{ContractMicrokernel, MicrokernelNode, StagePlan};
use crate::prepare::extract::{StageBlueprintMeta, StageExtractor};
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
        specs.check_no_epilogue()?;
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
        finalize_unit_contract(
            hw,
            stage,
            problem,
            &item,
            microkernel,
            partitioning,
            plane_width,
            MatmulRowsKind::Tiled,
            cube_order,
            contract,
            include_estimate,
            ContractMicrokernel::UnitRegisters(microkernel),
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
        finalize_unit_contract(
            hw,
            stage,
            problem,
            &item,
            microkernel,
            partitioning,
            plane_width,
            MatmulRowsKind::Whole,
            CubeOrder::RowMajor,
            contract,
            include_estimate,
            ContractMicrokernel::UnitWholeK(microkernel),
        )
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "shared finalization for unit-registers and unit-whole-k contraction stages"
)]
fn finalize_unit_contract(
    hw: &Hardware,
    stage: &StagePlan,
    problem: &TiledContractProblem,
    item: &MatmulWorkItem,
    microkernel: UnitRegistersMatmulMicrokernel,
    partitioning: TiledPartitioning,
    plane_width: u32,
    rows_kind: MatmulRowsKind,
    cube_order: CubeOrder,
    contract: Option<&SinkContract>,
    include_estimate: bool,
    contract_node: ContractMicrokernel,
) -> Result<PreparedStage, Decline> {
    let resources = CubeResources {
        plane_width,
        shared_memory: 0,
    };
    let grid = StageExtractor::grid_for_contract(hw, partitioning.as_tile(), resources, contract)?;
    let mut vectorization = Vectorization::new();
    microkernel.vectorize(&(), &mut vectorization);
    let widths = problem.resolve_float_widths(hw, &microkernel, &partitioning, vectorization);
    let compiled = partitioning.compiled_for(problem, None);
    let est_cube = partitioning.cube_space().space;
    let est_block = partitioning.leaf();
    let est_blocks_per_plane = partitioning
        .distributed(N)
        .expect("unit contraction distributes blocks to a plane's units");
    let masks_out = microkernel.output_write(problem.layouts.out) == MatmulOutputWrite::Masked;
    let contract_meta = Box::new(problem.base_bind_meta(
        &microkernel.statement(),
        item.kernel_elements(),
        rows_kind,
        &partitioning,
    ));
    let launch = problem.stage_launch(Scope::Unit, partitioning, resources, widths.out);
    let meta = StageBlueprintMeta {
        operand_widths: Some([widths.lhs, widths.rhs, widths.out]),
        masks_out,
        cube_order,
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
        MicrokernelNode::Contract(contract_node),
        meta,
        |grid, estimate| {
            estimate_unit(
                problem,
                item,
                &microkernel,
                &est_cube,
                &est_block,
                est_blocks_per_plane,
                rows_kind,
                grid,
                estimate,
            );
        },
    )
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
    CubeStagedContractPreparer::require_reads(problem, orders, &mut vectorization);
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
    reason = "analytical unit contraction staging estimate"
)]
fn estimate_unit(
    problem: &TiledContractProblem,
    item: &MatmulWorkItem,
    microkernel: &UnitRegistersMatmulMicrokernel,
    cube: &Space,
    block: &Space,
    blocks_per_plane: usize,
    rows_kind: MatmulRowsKind,
    grid: &Grid,
    estimate: &mut KernelEstimate,
) {
    let plane_row = block.extent(N) * blocks_per_plane;
    let (rhs_run, rhs_readers) = match rows_kind {
        MatmulRowsKind::Tiled => (plane_row, (cube.extent(M) / block.extent(M)) as u64),
        MatmulRowsKind::Whole => (
            match microkernel.statement().orders.rhs {
                BindingOrder::InBufferOrder => cube.extent(K),
                BindingOrder::Stated => plane_row,
            },
            1,
        ),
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
            rhs: rhs_readers,
            out: 1,
        },
        drain_atomics: 0,
        operand_bytes: problem.operand_bytes().map(|_, bytes| Some(bytes)),
    };
    estimate.staging = Some(staging.staging(item, cube));
    microkernel.estimate(item, &(), grid.planes(), estimate);
}
