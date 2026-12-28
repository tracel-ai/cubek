//! Compact cube grid sizing ([`PackedQueryGrid`]) for ragged `RunDelimited` dual-contraction
//! launches.

use core::num::NonZeroUsize;

use cubecl::prelude::CubeCount;
use cubecl::tile::Levels;
use cubek_std::Hardware;

use super::partitioning::DualContractPartitioning;
use super::specs::DualContractSpecs;
use crate::settings::DualContractRowOrder;

/// Grid placement for a cube dual-contraction launch over potentially ragged rows.
#[derive(Debug, Clone)]
pub enum PackedQueryGrid {
    /// Launch cubes directly from the partitioning's grid.
    FromPartitioning,
    /// Launch a compacted `(tiles, g_blocks, kv_heads)` grid and route active cubes in-kernel.
    Compact(CubeCount),
}

impl PackedQueryGrid {
    /// Selects between the partitioning's grid and a compacted `(tiles, g_blocks, kv_heads)` grid
    /// when `specs` uses `RunDelimited` rows and compaction either reduces cube count or brings `Z`
    /// within hardware limits.
    ///
    /// # Assumptions
    ///
    /// - `row_block >= 1` and `group_block >= 1`.
    pub(crate) fn from_specs(
        hw: &Hardware,
        specs: &DualContractSpecs,
        row_block: usize,
        group_block: usize,
    ) -> Self {
        let Some(total_rows) = specs.ragged_total_count() else {
            return Self::FromPartitioning;
        };
        let by_longest = specs
            .batch_count
            .saturating_mul(specs.query_count.div_ceil(row_block));
        let active_sequences = specs.batch_count.min(total_rows);
        let by_total = active_sequences
            .saturating_add((total_rows - active_sequences) / row_block)
            .min(total_rows);
        let max_tiles = match total_rows == 0 || by_longest == 0 {
            true => 0,
            false => by_total.min(by_longest),
        };
        let (max_x, max_y, max_z) = hw.properties.hardware.max_cube_count;
        let dense_z = specs.batch_count.saturating_mul(specs.kv_head_count);
        let compactable = by_longest > 0 && (max_tiles < by_longest || dense_z > max_z as usize);
        let x = max_tiles.max(1);
        let g_blocks = specs.group_count.div_ceil(group_block);
        let kv_heads = specs.kv_head_count;
        if !compactable
            || x > max_x as usize
            || g_blocks > max_y as usize
            || kv_heads > max_z as usize
        {
            return Self::FromPartitioning;
        }
        Self::Compact(CubeCount::Static(
            x as u32,
            g_blocks as u32,
            kv_heads as u32,
        ))
    }

    /// Builds the cube partitioning, concrete launch cube count, and compaction flag for `specs`.
    pub(crate) fn into_cube_partitioning(
        self,
        specs: &DualContractSpecs,
        tiling: Levels,
        page_steps: Option<NonZeroUsize>,
        row_order: DualContractRowOrder,
    ) -> (DualContractPartitioning, CubeCount, bool) {
        match self {
            Self::FromPartitioning => {
                let partitioning = DualContractPartitioning::new(
                    specs.space(),
                    tiling,
                    page_steps,
                    DualContractPartitioning::ONE_CUBE_A_BOX,
                    row_order,
                );
                let count = partitioning.as_tile().cube_count();
                (partitioning, count, false)
            }
            Self::Compact(count) => (
                DualContractPartitioning::compact_packed_rows(
                    specs.space(),
                    tiling,
                    page_steps,
                    row_order,
                ),
                count,
                true,
            ),
        }
    }
}
