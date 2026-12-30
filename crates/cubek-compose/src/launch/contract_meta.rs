//! Pure binding metadata settled during tiled-contraction preparation ([`ContractBindMeta`]).

use cubecl::ir::ElemType;
use cubecl::tile::Dimension;
use cubecl::tile::launch::CopyEngine;
use cubek_microkernel::matmul::{
    MatmulBlocks, MatmulLines, MatmulOperands, MatmulRowsKind, MatmulStage,
};
use cubek_std::layout::stored::{BlockScales, OuterScale};
use cubek_std::layout::{BindingOrder, ColumnRoles};

/// Pure binding metadata settled during tiled-contraction preparation and carried on
/// [`PreparedLaunch::contract_meta`](crate::PreparedLaunch::contract_meta) so runtime tensor
/// binding never re-runs microkernel selection or mutates the blueprint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContractBindMeta {
    /// Stage fill copy engine settled during preparation (`CopyEngine::Tma`, `CopyEngine::Units`,
    /// or `CopyEngine::AsyncCopy`).
    pub fill_engine: CopyEngine,
    /// Operand binding orders settled by the selected microkernel.
    pub orders: MatmulOperands<BindingOrder>,
    /// What one line of each operand's binding holds, as the selected microkernel reads it.
    pub lines: MatmulOperands<MatmulLines>,
    /// Per-operand block-scale binding mode settled for non-TMA launches.
    pub block_scales: MatmulOperands<BlockScales>,
    /// Microkernel-preferred block-scale binding mode passed to TMA packed descriptors.
    pub tma_block_scales: BlockScales,
    /// Microkernel-preferred outer-scale placement.
    pub outer_scale: OuterScale,
    /// Optional restated block-split space the microkernel planned over.
    pub planned_space: Option<MatmulBlocks>,
    /// Optional element type inputs decode into when staged (for example TF32 packed into `u32`).
    pub decoded_stage: Option<ElemType>,
    /// Settled stage dimensions for TMA descriptor landing, when staged.
    pub stage: Option<MatmulStage>,
    /// Settled kernel element types `[accum, lhs, rhs, out]`.
    pub kernel_elements: [ElemType; 4],
    /// Whether the selected microkernel uses block-scaled matrix instructions.
    pub is_block_scaled: bool,
    /// Whether the prepared launch marks `rhs` for evict-first streaming global loads.
    pub streaming_rhs: bool,
    /// Column roles the launch was prepared for (`Single` or `Pairs`).
    pub roles: ColumnRoles,
    /// Row-holding discipline the launch was prepared for (`Tiled` or `Whole`).
    pub rows_kind: MatmulRowsKind,
    /// Whether the partitioning overhangs the output (or places grouped rows).
    pub overhangs_output: bool,
    /// Rows covered by one cube's output box.
    pub box_row_count: usize,
    /// Per-role columns covered by one cube's output box.
    pub box_col_count: usize,
    /// Contraction depth covered by one cube's box.
    pub box_k_count: usize,
    /// Estimated registers per unit for the selected plane fragment microkernel, when staged.
    pub registers_per_unit_count: Option<u32>,
    /// Whether the staged cube pipeline holds its waiting stages in registers.
    pub ring_held_in_registers: bool,
    /// Batch dimensions distributed across the launch grid. Arrival Usage.
    pub distributed_batches: Vec<Dimension>,
}
