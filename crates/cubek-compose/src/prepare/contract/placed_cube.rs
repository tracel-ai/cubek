//! A cube-scope contraction placed on a device, one cube a box, ready to become a prepared stage
//! ([`PlacedCube`]).

use cubecl::tile::launch::Decline;
use cubecl::tile::space::CubeOrder;
use cubecl::tile::{Dimension, StageStorage};
use cubek_microkernel::matmul::cube::MatmulCubeSpace;
use cubek_microkernel::matmul::{
    MatmulMicrokernel, MatmulOperands, MatmulOutputWrite, MatmulRowsKind,
};
use cubek_std::Hardware;
use cubek_std::microkernel::Microkernel;
use cubek_std::routine::{CubeResources, Grid};
use cubek_std::scope::Scope;
use cubek_std::sink::SinkContract;

use super::cube_staged::CubeStagedContractPreparer;
use super::specs::TiledContractProblem;
use super::tiled_partitioning::TiledPartitioning;
use super::tiled_view::TiledView;
use crate::launch::contract_meta::ContractBindMeta;
use crate::planning::{ContractMicrokernel, MicrokernelNode, StagePlan};
use crate::prepare::extract::StageBlueprintMeta;
use crate::prepare::stage::PreparedStage;

/// A microkernel staging both operands for its units' registers, placed over a problem.
pub struct PlacedCube<M> {
    pub microkernel: M,
    pub node: ContractMicrokernel,
    pub partitioning: TiledPartitioning,
    pub storage: StageStorage,
    pub stage_count: usize,
    pub resources: CubeResources,
    pub grid: Grid,
    pub widths: MatmulOperands<usize>,
    /// Values of `K` one step of the partitioning's walked dimension counts.
    pub k_value_count: usize,
}

impl<M> PlacedCube<M>
where
    M: MatmulMicrokernel + Microkernel<CubeSpace = MatmulCubeSpace>,
{
    /// Builds the row-major cube-box partitioning for `microkernel` over `view`.
    pub fn partitioning_for(
        view: &TiledView<'_>,
        microkernel: &M,
        box_dimensions: &[Dimension],
    ) -> TiledPartitioning {
        view.partitioning(
            microkernel.statement().tiling,
            box_dimensions,
            CubeOrder::RowMajor,
        )
    }

    /// Finishes preparing this placement of `read`, `stated` as its microkernel re-read it.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when `contract` refuses the output this launch serves.
    pub fn finalize(
        self,
        hw: &Hardware,
        stage: &StagePlan,
        stated: &TiledContractProblem,
        read: &TiledContractProblem,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        let Self {
            microkernel,
            node,
            partitioning,
            storage,
            stage_count,
            resources,
            grid,
            widths,
            k_value_count,
        } = self;
        let item = TiledView::new(stated, MatmulRowsKind::Tiled)?.work_item();
        let read_blocks = TiledView::new(read, MatmulRowsKind::Tiled)?.blocks();
        let base = read.item_bind_meta(&microkernel, &item, MatmulRowsKind::Tiled, &partitioning);
        let contract_meta = ContractBindMeta {
            box_k_count: base.box_k_count * k_value_count,
            ..base
        };
        let compiled = partitioning.compiled_for(read, read_blocks.as_ref());
        let cube_space = partitioning.cube_space();
        let meta = StageBlueprintMeta {
            storage,
            tile_slot_count: stage_count as u16,
            masks_out: microkernel.output_write(read.layouts.out) == MatmulOutputWrite::Masked,
            ..StageBlueprintMeta::default()
        };
        let launch = read.stage_launch(Scope::Cube, partitioning, resources, widths.out);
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
            MicrokernelNode::Contract(node),
            meta,
            |grid, estimate| {
                microkernel.estimate(&item, &cube_space, grid.planes(), estimate);
                CubeStagedContractPreparer::with_staging(estimate, |staging| {
                    CubeStagedContractPreparer::apply_operand_bytes(
                        staging,
                        stated.operand_bytes(),
                    );
                });
            },
        )
    }
}
