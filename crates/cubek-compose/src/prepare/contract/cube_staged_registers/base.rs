use cubecl::tile::launch::Decline;
use cubecl::tile::space::CubeOrder;
use cubek_microkernel::matmul::cube::{
    CubeStagedRegistersMatmulMicrokernel, CubeStagedRegistersMatmulMicrokernelSettings,
    CubeStagedRegistersMatmulResolution,
};
use cubek_microkernel::matmul::{
    MatmulBlocks, MatmulMicrokernel, MatmulOperands, MatmulOutputWrite, MatmulRowsKind,
    MatmulWorkItem,
};
use cubek_std::Hardware;
use cubek_std::layout::stored::BlockScales;
use cubek_std::microkernel::Microkernel;
use cubek_std::routine::{CubeResources, Grid};
use cubek_std::scope::Scope;
use cubek_std::sink::SinkContract;

use super::widths::LineWidthResolver;
use crate::launch::bind_meta::StageBindMeta;
use crate::planning::{ContractMicrokernel, MicrokernelNode, StagePlan};
use crate::prepare::contract::cube_staged::CubeStagedContractPreparer;
use crate::prepare::contract::specs::{
    MATMUL_GROUPED_ROWS_UNREAD, TiledContractProblem, TiledContractSpecs,
};
use crate::prepare::contract::tiled_partitioning::TiledPartitioning;
use crate::prepare::contract::tiled_view::TiledView;
use crate::prepare::extract::{StageBlueprintMeta, StageExtractor};
use crate::prepare::stage::PreparedStage;

/// Prepares cube-scope contractions that stage both operands in shared memory for units
/// contracting in their registers, on devices without a matrix instruction.
pub struct CubeStagedRegistersContractPreparer;

impl CubeStagedRegistersContractPreparer {
    /// Purely prepares the first way the microkernel can read the operands that their buffers
    /// admit, packed inputs at their finest reads.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when the stage carries an epilogue, paired column roles or grouped rows,
    /// or when the microkernel, the grid, the operands' buffers or `contract` refuse every way.
    pub fn prepare(
        hw: &Hardware,
        stage: &StagePlan,
        specs: &TiledContractSpecs,
        settings: &CubeStagedRegistersMatmulMicrokernelSettings,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        specs.check_no_epilogue()?;
        let problem = specs.resolve(hw, contract)?;
        problem.check_single_role()?;
        problem.check_outer_scales()?;
        if problem.grouped_rows().is_some() {
            return Err(MATMUL_GROUPED_ROWS_UNREAD);
        }
        let stated = TiledView::new(&problem, MatmulRowsKind::Tiled)?;
        let finest = stated.blocks().map(|blocks: MatmulBlocks| blocks.finest());
        let problem = problem.read_as(finest);
        let view = TiledView::new(&problem, MatmulRowsKind::Tiled)?;
        let item = view.work_item();
        CubeStagedRegistersMatmulMicrokernel::admits(&item)?;

        let mut unserved = Decline::Unserved {
            why: CubeStagedRegistersMatmulMicrokernel::DECLINE,
        };
        for microkernel in CubeStagedRegistersMatmulMicrokernel::candidates(hw, &item, settings) {
            match PlacedStagedRegisters::new(hw, &problem, &view, &item, microkernel, contract) {
                Ok(placed) => {
                    return placed.finalize(hw, stage, &problem, &item, contract, include_estimate);
                }
                Err(decline) => unserved = decline,
            }
        }
        Err(unserved)
    }
}

/// A microkernel placed over a problem, one cube a box.
struct PlacedStagedRegisters {
    microkernel: CubeStagedRegistersMatmulMicrokernel,
    partitioning: TiledPartitioning,
    resolution: CubeStagedRegistersMatmulResolution,
    resources: CubeResources,
    grid: Grid,
    widths: MatmulOperands<usize>,
}

impl PlacedStagedRegisters {
    fn new(
        hw: &Hardware,
        problem: &TiledContractProblem,
        view: &TiledView<'_>,
        item: &MatmulWorkItem,
        microkernel: CubeStagedRegistersMatmulMicrokernel,
        contract: Option<&SinkContract>,
    ) -> Result<Self, Decline> {
        let partitioning = view.partitioning(
            microkernel.statement().tiling,
            &microkernel.box_dimensions(),
            CubeOrder::RowMajor,
        );
        let resolution = microkernel.resolve(hw, item, &partitioning.stage());
        let resources = CubeResources {
            plane_width: microkernel.plane_width() as u32,
            shared_memory: resolution.ring.bytes(),
        };
        let grid =
            StageExtractor::grid_for_contract(hw, partitioning.as_tile(), resources, contract)?;
        let widths = LineWidthResolver::new(problem, &microkernel, &partitioning).resolve(hw)?;
        partitioning.check_storage_tiles(
            problem,
            item.blocks.as_ref(),
            widths,
            MatmulOperands::all(BlockScales::Fields),
            &grid.launch.cube_count,
        )?;
        Ok(Self {
            microkernel,
            partitioning,
            resolution,
            resources,
            grid,
            widths,
        })
    }

    fn finalize(
        self,
        hw: &Hardware,
        stage: &StagePlan,
        problem: &TiledContractProblem,
        item: &MatmulWorkItem,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        let Self {
            microkernel,
            partitioning,
            resolution,
            resources,
            grid,
            widths,
        } = self;
        let statement = microkernel.statement();
        let contract_meta = Box::new(problem.base_bind_meta(
            &statement,
            item.kernel_elements(),
            MatmulRowsKind::Tiled,
            &partitioning,
        ));
        let cube_space = partitioning.cube_space();
        let meta = StageBlueprintMeta {
            storage: resolution.storage,
            tile_slot_count: microkernel.stage_count() as u16,
            operand_widths: Some([widths.lhs, widths.rhs, widths.out]),
            masks_out: microkernel.output_write(problem.layouts.out) == MatmulOutputWrite::Masked,
            compiled_partitioning: Some(partitioning.compiled_for(problem, item.blocks.as_ref())),
            bind_meta: Some(Box::new(StageBindMeta::Contract(contract_meta))),
            ..StageBlueprintMeta::default()
        };
        let launch = problem.stage_launch(Scope::Cube, partitioning, resources, widths.out);
        StageExtractor::new(stage).finalize_prepared_grid(
            hw,
            contract,
            include_estimate,
            grid,
            launch,
            &[],
            MicrokernelNode::Contract(ContractMicrokernel::CubeStagedRegisters(resolution.walk)),
            meta,
            |grid, estimate| {
                microkernel.estimate(item, &cube_space, grid.planes(), estimate);
                if let Some(staging) = estimate.staging.as_mut() {
                    CubeStagedContractPreparer::apply_operand_bytes(
                        staging,
                        problem.operand_bytes(),
                    );
                }
            },
        )
    }
}
