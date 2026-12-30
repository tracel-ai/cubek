//! A cube-scope contraction placed on a device, one cube a box, ready to become a prepared stage
//! ([`PlacedCube`]).

use cubecl::tile::StageStorage;
use cubecl::tile::launch::Decline;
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
use crate::launch::bind_meta::StageBindMeta;
use crate::launch::contract_meta::ContractBindMeta;
use crate::planning::{ContractMicrokernel, MicrokernelNode, StagePlan};
use crate::prepare::extract::{StageBlueprintMeta, StageExtractor};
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
        let base = read.base_bind_meta(
            &microkernel.statement(),
            item.kernel_elements(),
            MatmulRowsKind::Tiled,
            &partitioning,
        );
        let contract_meta = Box::new(ContractBindMeta {
            box_k_count: base.box_k_count * k_value_count,
            ..base
        });
        let cube_space = partitioning.cube_space();
        let meta = StageBlueprintMeta {
            storage,
            tile_slot_count: stage_count as u16,
            operand_widths: Some([widths.lhs, widths.rhs, widths.out]),
            masks_out: microkernel.output_write(read.layouts.out) == MatmulOutputWrite::Masked,
            compiled_partitioning: Some(partitioning.compiled_for(read, read_blocks.as_ref())),
            bind_meta: Some(Box::new(StageBindMeta::Contract(contract_meta))),
            ..StageBlueprintMeta::default()
        };
        let launch = read.stage_launch(Scope::Cube, partitioning, resources, widths.out);
        StageExtractor::new(stage).finalize_prepared_grid(
            hw,
            contract,
            include_estimate,
            grid,
            launch,
            &[],
            MicrokernelNode::Contract(node),
            meta,
            |grid, estimate| {
                microkernel.estimate(&item, &cube_space, grid.planes(), estimate);
                if let Some(staging) = estimate.staging.as_mut() {
                    CubeStagedContractPreparer::apply_operand_bytes(
                        staging,
                        stated.operand_bytes(),
                    );
                }
            },
        )
    }
}
