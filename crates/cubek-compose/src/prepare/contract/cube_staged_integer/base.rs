use cubecl::tile::launch::Decline;
use cubek_microkernel::matmul::cube::{
    CubeStagedIntegerMatmulMicrokernel, CubeStagedIntegerMatmulMicrokernelSettings,
};
use cubek_microkernel::matmul::{MatmulMicrokernel, MatmulRowsKind};
use cubek_std::Hardware;
use cubek_std::microkernel::Microkernel;
use cubek_std::routine::CubeResources;
use cubek_std::sink::SinkContract;

use super::widths::WordWidthResolver;
use crate::planning::{ContractMicrokernel, StagePlan};
use crate::prepare::contract::placed_cube::PlacedCube;
use crate::prepare::contract::specs::{TiledContractProblem, TiledContractSpecs};
use crate::prepare::contract::tiled_view::TiledView;
use crate::prepare::extract::StageExtractor;
use crate::prepare::stage::PreparedStage;

/// Declined when inputs staged as codes are under scales that cannot be taken out of the sum.
pub const MATMUL_SLAB_ROW_SCALES_UNFACTORED: Decline = Decline::Unserved {
    why: "a cube staging codes under their block scales takes every coarser scale out of the sum, \
          which a stack whose slabs each scale rows of their own does not leave",
};

/// Prepares cube-scope contractions of two inputs packed in 8-bit integers, staged as they are
/// stored for units multiplying them four at a time with the packed integer dot product.
pub struct CubeStagedIntegerContractPreparer;

impl CubeStagedIntegerContractPreparer {
    /// Purely prepares `stage` with `K` counted in the words both inputs lie in.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when the stage carries an epilogue, paired column roles, grouped rows or
    /// scales a slab's rows hold apart, when an input holds other than 8-bit integers in rows along
    /// `K`, or when the grid or `contract` refuses the box.
    pub fn prepare(
        hw: &Hardware,
        stage: &StagePlan,
        specs: &TiledContractSpecs,
        settings: &CubeStagedIntegerMatmulMicrokernelSettings,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        specs.check_no_epilogue()?;
        let stated = specs.resolve(hw, contract)?;
        stated.check_single_role()?;
        stated.check_no_slab_row_scales(MATMUL_SLAB_ROW_SCALES_UNFACTORED)?;
        stated.check_ungrouped()?;
        let item = TiledView::new(&stated, MatmulRowsKind::Tiled)?.work_item();
        let microkernel = CubeStagedIntegerMatmulMicrokernel::best(hw, &item, settings)?;
        let read = stated.read_as(microkernel.statement().planned_space);
        placed(hw, &read, microkernel, contract)?.finalize(
            hw,
            stage,
            &stated,
            &read,
            contract,
            include_estimate,
        )
    }
}

/// `microkernel` placed over `read`, one cube a box.
fn placed(
    hw: &Hardware,
    read: &TiledContractProblem,
    microkernel: CubeStagedIntegerMatmulMicrokernel,
    contract: Option<&SinkContract>,
) -> Result<PlacedCube<CubeStagedIntegerMatmulMicrokernel>, Decline> {
    let view = TiledView::new(read, MatmulRowsKind::Tiled)?;
    let partitioning =
        PlacedCube::partitioning_for(&view, &microkernel, &microkernel.box_dimensions());
    let resolution = microkernel.resolve(hw, &view.work_item(), &partitioning.stage());
    let resources = CubeResources {
        plane_width: microkernel.plane_width() as u32,
        shared_memory: resolution.ring.bytes(),
    };
    let grid = StageExtractor::grid_for_contract(hw, partitioning.as_tile(), resources, contract)?;
    let widths = WordWidthResolver::new(read, &microkernel, &partitioning).resolve(hw);
    Ok(PlacedCube {
        node: ContractMicrokernel::CubeStagedInteger(resolution.walk),
        partitioning,
        storage: resolution.storage,
        stage_count: microkernel.stage_count(),
        resources,
        grid,
        widths,
        k_value_count: CubeStagedIntegerMatmulMicrokernel::VALUES_PER_WORD,
        microkernel,
    })
}
