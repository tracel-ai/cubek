use cubecl::tile::launch::Decline;
use cubecl::tile::space::CubeOrder;
use cubek_microkernel::matmul::cube::{
    CubeStagedRegistersMatmulMicrokernel, CubeStagedRegistersMatmulMicrokernelSettings,
};
use cubek_microkernel::matmul::{MatmulBlocks, MatmulMicrokernel, MatmulOperands, MatmulRowsKind};
use cubek_std::Hardware;
use cubek_std::layout::stored::BlockScales;
use cubek_std::microkernel::Microkernel;
use cubek_std::routine::CubeResources;
use cubek_std::sink::SinkContract;

use super::widths::LineWidthResolver;
use crate::planning::{ContractMicrokernel, StagePlan};
use crate::prepare::contract::placed_cube::PlacedCube;
use crate::prepare::contract::specs::{
    MATMUL_GROUPED_ROWS_UNREAD, TiledContractProblem, TiledContractSpecs,
};
use crate::prepare::contract::tiled_view::TiledView;
use crate::prepare::extract::StageExtractor;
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
        let stated = specs.resolve(hw, contract)?;
        stated.check_single_role()?;
        stated.check_outer_scales()?;
        if stated.grouped_rows().is_some() {
            return Err(MATMUL_GROUPED_ROWS_UNREAD);
        }
        let blocks = TiledView::new(&stated, MatmulRowsKind::Tiled)?.blocks();
        let read = stated.read_as(blocks.map(|blocks: MatmulBlocks| blocks.finest()));
        let view = TiledView::new(&read, MatmulRowsKind::Tiled)?;
        let item = view.work_item();
        CubeStagedRegistersMatmulMicrokernel::admits(&item)?;

        let mut unserved = Decline::Unserved {
            why: CubeStagedRegistersMatmulMicrokernel::DECLINE,
        };
        for microkernel in CubeStagedRegistersMatmulMicrokernel::candidates(hw, &item, settings) {
            match placed(hw, &read, &view, microkernel, contract) {
                Ok(placed) => {
                    return placed.finalize(hw, stage, &stated, &read, contract, include_estimate);
                }
                Err(decline) => unserved = decline,
            }
        }
        Err(unserved)
    }
}

/// `microkernel` placed over `read`, one cube a box.
fn placed(
    hw: &Hardware,
    read: &TiledContractProblem,
    view: &TiledView<'_>,
    microkernel: CubeStagedRegistersMatmulMicrokernel,
    contract: Option<&SinkContract>,
) -> Result<PlacedCube<CubeStagedRegistersMatmulMicrokernel>, Decline> {
    let item = view.work_item();
    let partitioning = view.partitioning(
        microkernel.statement().tiling,
        &microkernel.box_dimensions(),
        CubeOrder::RowMajor,
    );
    let resolution = microkernel.resolve(hw, &item, &partitioning.stage());
    let resources = CubeResources {
        plane_width: microkernel.plane_width() as u32,
        shared_memory: resolution.ring.bytes(),
    };
    let grid = StageExtractor::grid_for_contract(hw, partitioning.as_tile(), resources, contract)?;
    let widths = LineWidthResolver::new(read, &microkernel, &partitioning).resolve(hw)?;
    partitioning.check_storage_tiles(
        read,
        item.blocks.as_ref(),
        widths,
        MatmulOperands::all(BlockScales::Fields),
        &grid.launch.cube_count,
    )?;
    Ok(PlacedCube {
        node: ContractMicrokernel::CubeStagedRegisters(resolution.walk),
        partitioning,
        storage: resolution.storage,
        stage_count: microkernel.stage_count(),
        resources,
        grid,
        widths,
        k_value_count: 1,
        microkernel,
    })
}
