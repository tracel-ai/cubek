//! Compact cube grid and in-kernel tile routing for packed-query attention launches.
//!
//! When sequences' queries lie end-to-end (`AttentionQueries::Packed`), the total number of
//! queries across all `batch` sequences is bounded by `total_queries`, even when `batch` is a
//! large serving admission cap (e.g. 129 slots where 1 sequence prefills and most slots are
//! empty). Launching `batch * ceil(longest / q_block)` cubes wastes nearly the entire grid on
//! empty sequences; collapsing `(B, Q)` onto the grid's X axis launches at most
//! [`PackedQueryGrid`]'s tile bound and routes each active cube to its `(sequence, q_block)`.

use crate::kernels::{AttentionRoutineProblem, QueryLayout};
use cubecl::prelude::*;
use cubek_std::Hardware;

/// Condition violated when a compact packed-query blueprint is dispatched without `query_ends`.
pub const COMPACT_REQUIRES_QUERY_ENDS: &str = "a compact packed-query launch requires query_ends";

/// The grid a cube routine's launch over queries spreads its cubes on: as its partitioning deals
/// them, or compacted onto `(tiles, g_blocks, kv_heads)` where the queries lie end to end, each
/// cube routed to its `(sequence, q_block)` ([`PackedTileRoute`]).
#[derive(Debug, Clone)]
pub enum PackedQueryGrid {
    FromPartitioning,
    Compact(CubeCount),
}

impl PackedQueryGrid {
    /// Host-side cap on the number of `q_block`-sized tiles a single sequence can occupy.
    ///
    /// Clamping `longest` to `total_queries` before dividing in `usize` avoids both `u32`
    /// truncation and device-side `u32` overflow while staying exact (every sequence run is
    /// clamped to `total_queries` in [`PackedTileRoute::route`]).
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

    /// The grid a launch over `problem` on `hw` spreads its cubes on, boxes of `q_block` queries
    /// and `g_block` heads: compacted only where `problem`'s queries lie end to end, the compact
    /// grid fits `hw`'s, and either it spawns strictly fewer cubes than the partitioning's
    /// `batch · ceil(longest / q_block)` (no `O(batch)` scan where dense decode batches or a
    /// single sequence save none), or the partitioning's `Z`, a cube a sequence and key head,
    /// exceeds the device's while the compact grid fits.
    ///
    /// # Assumptions
    ///
    /// - `q_block >= 1` and `g_block >= 1`.
    /// - `problem` holds a query ([`AttentionRoutineProblem::admit_extents`]).
    pub fn for_problem(
        hw: &Hardware,
        problem: &AttentionRoutineProblem,
        q_block: usize,
        g_block: usize,
    ) -> Self {
        let QueryLayout::EndToEnd {
            total_count: total_queries,
        } = problem.queries
        else {
            return Self::FromPartitioning;
        };
        let by_longest = problem
            .batch_count
            .saturating_mul(problem.query_count.div_ceil(q_block));
        let max_tiles = tile_bound(
            total_queries,
            problem.batch_count,
            problem.query_count,
            q_block,
        );
        let max_cube = hw.properties.hardware.max_cube_count;
        let dense_z = problem.batch_count.saturating_mul(problem.kv_head_count);
        if by_longest == 0 || !should_compact(max_tiles, by_longest, dense_z, max_cube.2) {
            return Self::FromPartitioning;
        }
        let x = max_tiles.max(1);
        let g_blocks = problem.group_count.div_ceil(g_block);
        let kv_heads = problem.kv_head_count;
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

/// Tight upper bound on the number of non-empty `q_block`-sized query tiles any partition of
/// `total_queries` queries across `batch` sequences (each of length at most `longest`) can span.
///
/// # Assumptions
///
/// - `q_block >= 1`.
///
/// # Guarantees
///
/// For every sequence partition `q_0 + ... + q_{batch-1} <= total_queries` with
/// `q_i <= longest`, `sum_i ceil(q_i / q_block) <= tile_bound(...)`.
fn tile_bound(total_queries: usize, batch: usize, longest: usize, q_block: usize) -> usize {
    if total_queries == 0 || batch == 0 || longest == 0 {
        return 0;
    }
    let active_sequences = batch.min(total_queries);
    let extra_tiles = (total_queries - active_sequences) / q_block;
    let by_total = active_sequences
        .saturating_add(extra_tiles)
        .min(total_queries);
    let by_longest = batch.saturating_mul(longest.div_ceil(q_block));
    by_total.min(by_longest)
}

/// Whether a compact grid of `max_tiles` tiles is worth it against the partitioning's
/// `by_longest` cubes along the queries and `dense_z` along `Z`, on a device of `max_z`.
fn should_compact(max_tiles: usize, by_longest: usize, dense_z: usize, max_z: u32) -> bool {
    max_tiles < by_longest || dense_z > max_z as usize
}

/// Whether a grid of `x · g_blocks · kv_heads` cubes fits the device's.
fn fits_hardware(
    x: usize,
    g_blocks: usize,
    kv_heads: usize,
    (max_x, max_y, max_z): (u32, u32, u32),
) -> bool {
    x <= max_x as usize && g_blocks <= max_y as usize && kv_heads <= max_z as usize
}

/// Re-exported in-kernel tile router for compacted packed-query launches (used in unit tests).
#[cfg(test)]
pub use cubek_compose::PackedTileRoute;

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::{ElemType, FloatKind};
    use cubek_std::devices;

    fn base_problem() -> AttentionRoutineProblem {
        AttentionRoutineProblem::dense(
            (1, 32, 8),
            (32, 64),
            (128, 128),
            ElemType::Float(FloatKind::F16),
        )
    }

    /// The compact grid's dims, where the launch compacts.
    fn compact_dims(grid: PackedQueryGrid) -> Option<(u32, u32, u32)> {
        match grid {
            PackedQueryGrid::FromPartitioning => None,
            PackedQueryGrid::Compact(CubeCount::Static(x, y, z)) => Some((x, y, z)),
            PackedQueryGrid::Compact(CubeCount::Dynamic(_)) => panic!("expected static cube count"),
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
        let grid = PackedQueryGrid::for_problem(&hw, &base_problem(), 32, 4);
        assert_eq!(compact_dims(grid), None);
    }

    #[test]
    fn the_grid_skips_compaction_when_single_sequence_saves_no_cubes() {
        let hw = devices::rtx_pro_6000();
        let single = AttentionRoutineProblem {
            queries: QueryLayout::EndToEnd { total_count: 1024 },
            query_count: 1024,
            ..base_problem()
        };
        let grid = PackedQueryGrid::for_problem(&hw, &single, 32, 4);
        assert_eq!(compact_dims(grid), None);
    }

    #[test]
    fn the_grid_skips_compaction_when_dense_decode_saves_no_cubes() {
        let hw = devices::rtx_pro_6000();
        let decode = AttentionRoutineProblem {
            batch_count: 128,
            query_count: 1,
            queries: QueryLayout::EndToEnd { total_count: 128 },
            ..base_problem()
        };
        let grid = PackedQueryGrid::for_problem(&hw, &decode, 32, 4);
        assert_eq!(compact_dims(grid), None);
    }

    #[test]
    fn the_grid_compacts_sparse_serving_batch() {
        let hw = devices::rtx_pro_6000();
        let serving = AttentionRoutineProblem {
            batch_count: 129,
            query_count: 1024,
            queries: QueryLayout::EndToEnd { total_count: 1024 },
            ..base_problem()
        };
        let grid = PackedQueryGrid::for_problem(&hw, &serving, 32, 4);
        assert_eq!(compact_dims(grid), Some((156, 1, 8)));
    }

    #[test]
    fn the_grid_compacts_when_default_z_exceeds_hardware_limit() {
        let hw = devices::rtx_pro_6000();
        let (_, _, max_z) = hw.properties.hardware.max_cube_count;
        let wide_decode = AttentionRoutineProblem {
            batch_count: (max_z as usize) + 1,
            query_count: 1,
            queries: QueryLayout::EndToEnd {
                total_count: (max_z as usize) + 1,
            },
            ..base_problem()
        };
        let grid = PackedQueryGrid::for_problem(&hw, &wide_decode, 32, 4);
        assert_eq!(compact_dims(grid), Some((max_z + 1, 1, 8)));
    }

    #[test]
    fn the_grid_skips_compaction_when_compact_grid_exceeds_hardware_cap() {
        let mut hw = devices::rtx_pro_6000();
        std::sync::Arc::make_mut(&mut hw.properties)
            .hardware
            .max_cube_count
            .0 = 64;
        let serving = AttentionRoutineProblem {
            batch_count: 129,
            query_count: 1024,
            queries: QueryLayout::EndToEnd { total_count: 1024 },
            ..base_problem()
        };
        let grid = PackedQueryGrid::for_problem(&hw, &serving, 32, 4);
        assert_eq!(compact_dims(grid), None);
    }
}
