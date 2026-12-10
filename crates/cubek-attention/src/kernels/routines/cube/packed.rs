use crate::kernels::AttentionRoutineProblem;
use cubecl::CubeCount;
use cubecl::client::Client;
use cubecl::{self as cubecl, cube, prelude::*};

/// Tight upper bound on active `(sequence, q_block)` boxes across `batch` sequences whose
/// cumulative query count is at most `total_queries` and whose longest sequence has at most
/// `longest` queries.
///
/// Let `k <= min(batch, total_queries)` sequences hold at least one query (`q_i >= 1`), with
/// `sum q_i <= total_queries`. Then
/// `sum ceil(q_i / q_block) = k + sum floor((q_i - 1) / q_block) <= k + floor((total_queries - k) / q_block)`.
/// Because `k + floor((total_queries - k) / q_block)` is non-decreasing in `k`, it reaches its
/// maximum at `k = min(batch, total_queries)`.
pub(crate) fn packed_query_tile_bound(
    batch: usize,
    longest: usize,
    total_queries: usize,
    q_block: usize,
) -> usize {
    let by_longest = batch.saturating_mul(longest.div_ceil(q_block));
    let non_empty = batch.min(total_queries);
    let by_total = non_empty + total_queries.saturating_sub(non_empty) / q_block;
    by_longest.min(by_total)
}

/// Cube grid for a cube-scoped attention launch, compacted across packed sequences when the
/// compact tile bound fits in the device's `x` grid limit.
///
/// Returns `(cube_count, compact)`. When `compact` is `true`, `CUBE_POS_X` indexes the compacted
/// `(sequence, q_block)` tiles up to [`packed_query_tile_bound`], `CUBE_POS_Y` indexes head-group
/// tiles, and `CUBE_POS_Z` indexes key/value heads.
pub(crate) fn packed_query_cube_count(
    client: &Client,
    problem: &AttentionRoutineProblem,
    q_block: usize,
    g_block: usize,
    total_queries: usize,
    default_count: CubeCount,
) -> (CubeCount, bool) {
    if !problem.packed_queries {
        return (default_count, false);
    }
    let max_tiles = packed_query_tile_bound(problem.batch, problem.seq_q, total_queries, q_block);
    let g_blocks = problem.group.div_ceil(g_block);
    let kv_heads = problem.num_kv_heads;
    let (max_x, max_y, max_z) = client.properties().hardware.max_cube_count;
    let tiles = max_tiles.max(1);
    if tiles <= max_x as usize && g_blocks <= max_y as usize && kv_heads <= max_z as usize {
        (
            CubeCount::Static(tiles as u32, g_blocks as u32, kv_heads as u32),
            true,
        )
    } else {
        (default_count, false)
    }
}

/// The `(sequence, q_block)` box routed to this cube in a compacted packed-queries launch.
#[derive(CubeType)]
pub(crate) struct PackedTileRoute {
    pub sequence: usize,
    pub q_block: usize,
    pub valid: bool,
}

/// Maps `CUBE_POS_X` (compact tile index) to `(sequence, local_q_block)` over `ends[0..batch]`.
///
/// Each sequence's query count is clamped to `[0, queries]` as `VisibleKeys::new` clamps it, and
/// its tile count is capped at `ceil(longest / q_block_size)` so every routed tile lies within the
/// partitioning's `Q` tiles. Under `last_first`, each sequence's tiles are ordered from its last
/// box to its first so heavier causal boxes launch first.
#[cube]
pub(crate) fn route_packed_tile(
    ends: &Tensor<u32>,
    queries: u32,
    longest: u32,
    #[comptime] q_block_size: usize,
    #[comptime] last_first: bool,
) -> PackedTileRoute {
    let tile_idx = CUBE_POS_X;
    let q_block_u32 = comptime!(q_block_size as u32);
    let max_q_blocks = longest.div_ceil(q_block_u32);
    let num_sequences = ends.shape(0);
    let last_end = ends[num_sequences - 1usize].min(queries);

    let mut target_seq = 0usize;
    let mut target_q_block = 0usize;
    let mut found = false;
    let mut seen_tiles = 0u32;
    let mut prev_end = 0u32;
    let mut seq = 0usize;

    while seq < num_sequences && !found && prev_end < last_end {
        let end = ends[seq].min(queries);
        let start = prev_end.min(end);
        prev_end = end;
        let len_q = end - start;
        let seq_tiles = len_q.div_ceil(q_block_u32).min(max_q_blocks);
        if tile_idx < seen_tiles + seq_tiles {
            target_seq = seq;
            let local = tile_idx - seen_tiles;
            let block = match comptime!(last_first) {
                true => seq_tiles - 1u32 - local,
                false => local,
            };
            target_q_block = block as usize;
            found = true;
        }
        seen_tiles += seq_tiles;
        seq += 1;
    }

    PackedTileRoute {
        sequence: target_seq,
        q_block: target_q_block,
        valid: found,
    }
}

#[cfg(test)]
mod tests {
    use super::packed_query_tile_bound;

    /// The bound matches exact grid size for a single sequence and shrinks empty-sequence grids
    /// by over an order of magnitude for typical serving batches.
    #[test]
    fn packed_query_tile_bound_holds_for_single_and_serving_batches() {
        // Single sequence: exact ceil(Q / Q_block).
        assert_eq!(packed_query_tile_bound(1, 2048, 2048, 64), 32);
        assert_eq!(packed_query_tile_bound(1, 40, 40, 32), 2);
        // Serving batch (B=129, width=2048, Q_block=64): 158 vs 129*32 = 4128.
        assert_eq!(packed_query_tile_bound(129, 2048, 2048, 64), 158);
        // Narrow prefill (B=129, width=32, Q_block=32): at most 32 non-empty sequences.
        assert_eq!(packed_query_tile_bound(129, 32, 32, 32), 32);
        // Zero queries.
        assert_eq!(packed_query_tile_bound(129, 0, 0, 64), 0);
    }

    /// Exhaustively checks that every valid partition of `<= total` queries across `batch`
    /// sequences with max length `<= longest` needs at most `packed_query_tile_bound` tiles.
    #[test]
    fn packed_query_tile_bound_never_underestimates() {
        for q_block in [1, 2, 4, 8] {
            for total in 0..=16 {
                for longest in 1..=total.max(1) {
                    let bound = packed_query_tile_bound(4, longest, total, q_block);
                    for a in 0..=longest.min(total) {
                        for b in 0..=longest.min(total - a) {
                            for c in 0..=longest.min(total - a - b) {
                                for d in 0..=longest.min(total - a - b - c) {
                                    let needed = [a, b, c, d]
                                        .into_iter()
                                        .map(|q| q.div_ceil(q_block))
                                        .sum::<usize>();
                                    assert!(
                                        needed <= bound,
                                        "q_block={q_block} total={total} longest={longest} \
                                         runs=[{a},{b},{c},{d}] needed={needed} > bound={bound}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
