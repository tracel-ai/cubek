//! In-kernel tile routing ([`PackedTileRoute`]) for compacted packed-query attention launches.

use cubecl::tile::Partitioning;
use cubecl::{self as cubecl, prelude::*};
use cubek_microkernel::attention::Q;

/// The `(sequence, q_block)` routed to a compact packed-query cube, or `valid == false` when this
/// cube lies past the actual active tile count for the current `ends`.
#[derive(CubeType, Clone, Copy)]
pub struct PackedTileRoute {
    /// Routed sequence index along `B`.
    pub sequence: usize,
    /// Routed query-block index along `Q` within `sequence`.
    pub q_block: usize,
    /// Whether this cube maps to an active tile.
    pub valid: bool,
}

#[cube]
impl PackedTileRoute {
    /// Routes the current compact cube using `partitioning`'s `Q` traversal order and `query_ends`.
    ///
    /// # Assumptions
    ///
    /// - `query_ends` is `ComptimeOption::Some`.
    /// - `q_block_size >= 1`.
    /// - `max_q_blocks` equals the host-computed cap on `q_block`-sized tiles per sequence.
    #[allow(
        clippy::clone_on_copy,
        reason = "cube macro expands ComptimeOption clone"
    )]
    pub fn from_partitioning(
        partitioning: &Partitioning,
        query_ends: &ComptimeOption<&Tensor<u32>>,
        queries: u32,
        max_q_blocks: u32,
        #[comptime] q_block_size: usize,
    ) -> PackedTileRoute {
        #[comptime]
        let ends = match query_ends.clone() {
            ComptimeOption::Some(ends) => ends,
            ComptimeOption::None => {
                comptime!(panic!("compact packed-query launch requires query_ends"))
            }
        };
        let last_first = comptime!(
            partitioning
                .levels()
                .iter()
                .any(|level| level.is_reversed(Q))
        );
        PackedTileRoute::route(ends, queries, max_q_blocks, q_block_size, last_first)
    }

    /// Maps `CUBE_POS_X` (compact tile index) to `(sequence, local_q_block)` over `ends[0..batch]`.
    ///
    /// # Assumptions
    ///
    /// - `ends` is a rank-1 tensor of non-decreasing cumulative query counts with `ends.shape(0) >= 1`.
    /// - `q_block_size >= 1`.
    ///
    /// # Guarantees
    ///
    /// - Each active tile index in `0..active_tiles` maps bijectively to `(sequence, q_block)`
    ///   with `q_block < max_q_blocks`, ordered last-first within each sequence when `last_first`
    ///   is true.
    /// - Surplus cubes beyond `active_tiles` return `valid == false` and early-exit once
    ///   `prev_end >= last_end`.
    /// - Respects `ends.stride(0)` and never overflows `u32` arithmetic.
    pub fn route(
        ends: &Tensor<u32>,
        queries: u32,
        max_q_blocks: u32,
        #[comptime] q_block_size: usize,
        #[comptime] last_first: bool,
    ) -> PackedTileRoute {
        let num_sequences = ends.shape(0);
        let mut target_seq = 0usize;
        let mut target_q_block = 0usize;
        let mut found = false;
        if num_sequences > 0usize && queries > 0u32 && max_q_blocks > 0u32 {
            scan_packed_tiles(
                ends,
                num_sequences,
                queries,
                max_q_blocks,
                q_block_size,
                last_first,
                &mut target_seq,
                &mut target_q_block,
                &mut found,
            );
        }
        PackedTileRoute {
            sequence: target_seq,
            q_block: target_q_block,
            valid: found,
        }
    }
}

#[cube]
#[allow(
    clippy::too_many_arguments,
    reason = "forwards routing inputs and mutable output fields inside cube expansion"
)]
fn scan_packed_tiles(
    ends: &Tensor<u32>,
    num_sequences: usize,
    queries: u32,
    max_q_blocks: u32,
    #[comptime] q_block_size: usize,
    #[comptime] last_first: bool,
    target_seq: &mut usize,
    target_q_block: &mut usize,
    found: &mut bool,
) {
    let q_block_u32 = comptime!(q_block_size as u32);
    let stride = ends.stride(0);
    let last_end = ends[(num_sequences - 1usize) * stride].min(queries);
    let mut remaining = CUBE_POS_X;
    let mut prev_end = 0u32;
    let mut seq = 0usize;

    while seq < num_sequences && !*found && prev_end < last_end {
        let end = ends[seq * stride].min(queries);
        let start = prev_end.min(end);
        prev_end = end;
        let len_q = end - start;
        let seq_tiles = ceil_div_u32(len_q, q_block_u32).min(max_q_blocks);
        if remaining < seq_tiles {
            mark_found(
                target_seq,
                target_q_block,
                found,
                seq,
                select_q_block(remaining, seq_tiles, last_first),
            );
        } else {
            remaining -= seq_tiles;
        }
        seq += 1usize;
    }
}

#[cube]
fn mark_found(
    target_seq: &mut usize,
    target_q_block: &mut usize,
    found: &mut bool,
    sequence: usize,
    q_block: usize,
) {
    *target_seq = sequence;
    *target_q_block = q_block;
    *found = true;
}

/// Overflow-free `ceil(n / d)` for `u32` (assumes `d >= 1`).
#[cube(harness)]
fn ceil_div_u32(n: u32, d: u32) -> u32 {
    let nonzero = (n.max(1u32) - 1u32) / d + 1u32;
    select(n > 0u32, nonzero, 0u32)
}

/// The tile of a sequence of `seq_tiles` its `local`-th cube takes: in order, or last first.
#[cube(harness)]
fn select_q_block(local: u32, seq_tiles: u32, #[comptime] last_first: bool) -> usize {
    if last_first {
        (seq_tiles - 1u32 - local) as usize
    } else {
        local as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::TestRuntime;

    #[test]
    fn a_ceiling_division_counts_whole_tiles() {
        let counts = [(0, 4), (1, 4), (4, 4), (5, 4)]
            .map(|(n, d)| ceil_div_u32::harness::<TestRuntime>(n, d));
        assert_eq!(counts, [0, 1, 1, 2]);
    }

    #[test]
    fn a_ceiling_division_of_the_largest_count_does_not_overflow() {
        assert_eq!(
            ceil_div_u32::harness::<TestRuntime>(u32::MAX, 32),
            u32::MAX / 32 + 1
        );
    }

    #[test]
    fn a_tile_is_taken_in_order() {
        let blocks = [0, 1, 2].map(|local| select_q_block::harness::<TestRuntime>(local, 3, false));
        assert_eq!(blocks, [0, 1, 2]);
    }

    #[test]
    fn a_tile_is_taken_last_first() {
        let blocks = [0, 1, 2].map(|local| select_q_block::harness::<TestRuntime>(local, 3, true));
        assert_eq!(blocks, [2, 1, 0]);
    }
}
