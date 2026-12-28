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
    /// Host-side cap on the number of `q_block`-sized tiles a single sequence can occupy.
    ///
    /// Clamping `longest` to `total_queries` before dividing in `usize` avoids both `u32`
    /// truncation and device-side `u32` overflow while staying exact (every sequence run is
    /// clamped to `total_queries` in [`crate::PackedTileRoute::route`]).
    ///
    /// # Assumptions
    ///
    /// - `q_block >= 1`.
    pub fn max_q_blocks(longest: usize, total_queries: usize, q_block: usize) -> u32 {
        longest
            .min(total_queries)
            .div_ceil(q_block)
            .min(u32::MAX as usize) as u32
    }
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

/// Tight upper bound on the number of non-empty `row_block`-sized query tiles any partition of
/// `total_rows` rows across `batch` sequences (each of length at most `longest`) can span.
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

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::layout::ElemAlignment;
    use cubek_microkernel::dual_contract::{DualContractOperands, DualContractReading};
    use cubek_std::band::BandVisibility;
    use cubek_std::devices;

    use crate::prepare::dual_contract::specs::{DualContractCacheLayout, DualContractQueryLayout};

    fn base_specs() -> DualContractSpecs {
        let f16 = ElemType::Float(FloatKind::F16);
        let align = ElemAlignment::dense_rows(128);
        DualContractSpecs {
            batch_count: 1,
            kv_head_count: 8,
            group_count: 4,
            query_count: 32,
            key_count: 64,
            head_dim_count: 128,
            value_dim_count: 128,
            visibility: BandVisibility::All,
            elements: DualContractOperands {
                lhs: f16,
                rhs0: f16,
                rhs1: f16,
                out: f16,
            },
            elem_alignments: DualContractOperands {
                lhs: align,
                rhs0: align,
                rhs1: align,
                out: align,
            },
            start_bytes: DualContractOperands {
                lhs: 0,
                rhs0: 0,
                rhs1: 0,
                out: 0,
            },
            cache: DualContractCacheLayout::Sequences,
            queries: DualContractQueryLayout::Dense,
            reading: DualContractReading::AsStored,
        }
    }

    fn compact_dims(grid: PackedQueryGrid) -> Option<(u32, u32, u32)> {
        match grid {
            PackedQueryGrid::FromPartitioning => None,
            PackedQueryGrid::Compact(CubeCount::Static(x, y, z)) => Some((x, y, z)),
            PackedQueryGrid::Compact(CubeCount::Dynamic(_)) => panic!("expected static cube count"),
        }
    }

    fn enumerate_partitions(
        remaining_seqs: usize,
        remaining_q: usize,
        longest: usize,
        tiles_so_far: usize,
        q_block: usize,
        worst: &mut usize,
    ) {
        if remaining_seqs == 0 {
            *worst = (*worst).max(tiles_so_far);
            return;
        }
        let max_here = remaining_q.min(longest);
        for q in 0..=max_here {
            enumerate_partitions(
                remaining_seqs - 1,
                remaining_q - q,
                longest,
                tiles_so_far + q.div_ceil(q_block),
                q_block,
                worst,
            );
        }
    }

    #[test]
    fn tile_bound_never_underestimates_any_partition() {
        for q_block in [1usize, 2, 4, 8, 16] {
            for total in 0usize..=12 {
                for batch in 0usize..=6 {
                    for longest in 0usize..=total.max(1) {
                        let bound = tile_bound(total, batch, longest, q_block);
                        let mut worst = 0usize;
                        enumerate_partitions(batch, total, longest, 0, q_block, &mut worst);
                        assert!(
                            worst <= bound,
                            "q_block={q_block} total={total} batch={batch} longest={longest}: worst={worst} > bound={bound}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn tile_bound_matches_expected_serving_counts() {
        assert_eq!(tile_bound(1024, 1, 1024, 32), 32);
        assert_eq!(tile_bound(1024, 129, 1024, 32), 156);
        assert_eq!(tile_bound(32, 129, 32, 32), 32);
        assert_eq!(tile_bound(0, 129, 32, 32), 0);
    }

    #[test]
    fn max_q_blocks_clamps_to_total_queries_and_u32_max() {
        assert_eq!(PackedQueryGrid::max_q_blocks(1024, 13, 4), 4);
        assert_eq!(PackedQueryGrid::max_q_blocks(8, 13, 4), 2);
        assert_eq!(PackedQueryGrid::max_q_blocks(1024, 0, 32), 0);
        assert_eq!(
            PackedQueryGrid::max_q_blocks(usize::MAX, usize::MAX, 1),
            u32::MAX
        );
    }

    #[test]
    fn the_grid_leaves_non_packed_unchanged() {
        let hw = devices::rtx_pro_6000();
        let grid = PackedQueryGrid::from_specs(&hw, &base_specs(), 32, 4);
        assert_eq!(compact_dims(grid), None);
    }

    #[test]
    fn the_grid_skips_compaction_when_single_sequence_saves_no_cubes() {
        let hw = devices::rtx_pro_6000();
        let single = DualContractSpecs {
            queries: DualContractQueryLayout::RunDelimited {
                total_extent_count: Some(1024),
            },
            query_count: 1024,
            ..base_specs()
        };
        let grid = PackedQueryGrid::from_specs(&hw, &single, 32, 4);
        assert_eq!(compact_dims(grid), None);
    }

    #[test]
    fn the_grid_skips_compaction_when_dense_decode_saves_no_cubes() {
        let hw = devices::rtx_pro_6000();
        let decode = DualContractSpecs {
            batch_count: 128,
            query_count: 1,
            queries: DualContractQueryLayout::RunDelimited {
                total_extent_count: Some(128),
            },
            ..base_specs()
        };
        let grid = PackedQueryGrid::from_specs(&hw, &decode, 32, 4);
        assert_eq!(compact_dims(grid), None);
    }

    #[test]
    fn the_grid_compacts_sparse_serving_batch() {
        let hw = devices::rtx_pro_6000();
        let serving = DualContractSpecs {
            batch_count: 129,
            query_count: 1024,
            queries: DualContractQueryLayout::RunDelimited {
                total_extent_count: Some(1024),
            },
            ..base_specs()
        };
        let grid = PackedQueryGrid::from_specs(&hw, &serving, 32, 4);
        assert_eq!(compact_dims(grid), Some((156, 1, 8)));
    }

    #[test]
    fn the_grid_compacts_when_default_z_exceeds_hardware_limit() {
        let hw = devices::rtx_pro_6000();
        let (_, _, max_z) = hw.properties.hardware.max_cube_count;
        let wide_decode = DualContractSpecs {
            batch_count: (max_z as usize) + 1,
            query_count: 1,
            queries: DualContractQueryLayout::RunDelimited {
                total_extent_count: Some((max_z as usize) + 1),
            },
            ..base_specs()
        };
        let grid = PackedQueryGrid::from_specs(&hw, &wide_decode, 32, 4);
        assert_eq!(compact_dims(grid), Some((max_z + 1, 1, 8)));
    }

    #[test]
    fn the_grid_skips_compaction_when_compact_grid_exceeds_hardware_cap() {
        let mut hw = devices::rtx_pro_6000();
        std::sync::Arc::make_mut(&mut hw.properties)
            .hardware
            .max_cube_count
            .0 = 64;
        let serving = DualContractSpecs {
            batch_count: 129,
            query_count: 1024,
            queries: DualContractQueryLayout::RunDelimited {
                total_extent_count: Some(1024),
            },
            ..base_specs()
        };
        let grid = PackedQueryGrid::from_specs(&hw, &serving, 32, 4);
        assert_eq!(compact_dims(grid), None);
    }
}
