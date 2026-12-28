//! Compact cube grid sizing ([`PackedQueryGrid`]) for ragged `RunDelimited` dual-contraction
//! launches.

use cubecl::prelude::CubeCount;
use cubek_std::Hardware;

use super::specs::DualContractSpecs;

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
        let max_tiles = tile_bound(total_rows, specs.batch_count, specs.query_count, row_block);
        let max_cube = hw.properties.hardware.max_cube_count;
        let dense_z = specs.batch_count.saturating_mul(specs.kv_head_count);
        if by_longest == 0 || !should_compact(max_tiles, by_longest, dense_z, max_cube.2) {
            return Self::FromPartitioning;
        }
        let x = max_tiles.max(1);
        let g_blocks = specs.group_count.div_ceil(group_block);
        let kv_heads = specs.kv_head_count;
        if !fits_hardware(x, g_blocks, kv_heads, max_cube) {
            return Self::FromPartitioning;
        }
        Self::Compact(CubeCount::Static(
            x as u32,
            g_blocks as u32,
            kv_heads as u32,
        ))
    }
}

fn tile_bound(total_rows: usize, batch: usize, longest: usize, row_block: usize) -> usize {
    if total_rows == 0 || batch == 0 || longest == 0 {
        return 0;
    }
    let active_sequences = batch.min(total_rows);
    let extra_tiles = (total_rows - active_sequences) / row_block;
    let by_total = active_sequences.saturating_add(extra_tiles).min(total_rows);
    let by_longest = batch.saturating_mul(longest.div_ceil(row_block));
    by_total.min(by_longest)
}

fn should_compact(max_tiles: usize, by_longest: usize, dense_z: usize, max_z: u32) -> bool {
    max_tiles < by_longest || dense_z > max_z as usize
}

fn fits_hardware(
    x: usize,
    g_blocks: usize,
    kv_heads: usize,
    (max_x, max_y, max_z): (u32, u32, u32),
) -> bool {
    x <= max_x as usize && g_blocks <= max_y as usize && kv_heads <= max_z as usize
}
