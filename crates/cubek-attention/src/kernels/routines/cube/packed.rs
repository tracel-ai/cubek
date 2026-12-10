//! Compact cube grid and in-kernel tile routing for packed-query attention launches.
//!
//! When sequences' queries lie end-to-end (`AttentionQueries::Packed`), the total number of
//! queries across all `batch` sequences is bounded by `total_queries`, even when `batch` is a
//! large serving admission cap (e.g. 129 slots where 1 sequence prefills and most slots are
//! empty). Launching `batch * ceil(longest / q_block)` cubes wastes nearly the entire grid on
//! empty sequences; collapsing `(B, Q)` onto `CUBE_POS_X` launches at most
//! `packed_query_tile_bound` tiles and routes each active cube to its `(sequence, q_block)`.

use crate::kernels::AttentionRoutineProblem;
use cubecl::prelude::*;
use cubek_std::Hardware;

/// Tight upper bound on the number of non-empty `q_block`-sized query tiles any partition of
/// `total_queries` queries across `batch` sequences (each of length at most `longest`) can span.
///
/// # Assumptions
///
/// - `q_block >= 1`.
///
/// # Guarantees
///
/// For every sequence partition `q_0 + ... + q_{batch-1} <= total_queries` with `q_i <= longest`,
/// `sum_i ceil(q_i / q_block) <= packed_query_tile_bound(...)`.
pub fn packed_query_tile_bound(
    total_queries: usize,
    batch: usize,
    longest: usize,
    q_block: usize,
) -> usize {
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

/// Host-side cap on the number of `q_block`-sized tiles a single sequence can occupy.
///
/// Clamping `longest` to `total_queries` before dividing in `usize` avoids both `u32` truncation
/// and device-side `u32::div_ceil` overflow while staying exact (every sequence run is clamped to
/// `total_queries` in [`route_packed_tile`]).
pub fn packed_max_q_blocks(longest: usize, total_queries: usize, q_block: usize) -> u32 {
    longest
        .min(total_queries)
        .div_ceil(q_block)
        .min(u32::MAX as usize) as u32
}

/// Decides in Kernel Selection whether a packed-query launch should use the compact `(tiles,
/// g_blocks, kv_heads)` cube grid instead of the dense `default_count`.
///
/// Compaction is enabled only when `problem` carries a known `packed_query_count`, the compact
/// grid fits `hw.properties.hardware.max_cube_count`, and either:
/// - `max_tiles < batch * ceil(longest / q_block)` (strictly fewer cubes, avoiding an `O(batch)`
///   scan when dense decode batches or `batch == 1` save zero cubes), or
/// - `default_count`'s Z axis exceeds `max_z` while the compact grid fits.
pub fn packed_query_cube_count(
    hw: &Hardware,
    problem: &AttentionRoutineProblem,
    q_block: usize,
    g_block: usize,
    default_count: CubeCount,
) -> (CubeCount, bool) {
    let Some(total_queries) = problem.packed_query_count else {
        return (default_count, false);
    };
    if !problem.packed_queries {
        return (default_count, false);
    }
    let max_tiles = packed_query_tile_bound(total_queries, problem.batch, problem.seq_q, q_block);
    let by_longest = problem
        .batch
        .saturating_mul(problem.seq_q.div_ceil(q_block));
    let g_blocks = problem.group.div_ceil(g_block);
    let kv_heads = problem.num_kv_heads;
    let (max_x, max_y, max_z) = hw.properties.hardware.max_cube_count;
    let default_exceeds_z = match default_count {
        CubeCount::Static(_, _, z) => z > max_z,
        CubeCount::Dynamic(_) => false,
    };
    if max_tiles >= by_longest && !default_exceeds_z {
        return (default_count, false);
    }
    let x = max_tiles.max(1);
    if x > max_x as usize || g_blocks > max_y as usize || kv_heads > max_z as usize {
        return (default_count, false);
    }
    (
        CubeCount::Static(x as u32, g_blocks as u32, kv_heads as u32),
        true,
    )
}

/// The `(sequence, q_block)` routed to a compact packed-query cube, or `valid == false` when this
/// cube lies past the actual active tile count for the current `ends`.
#[derive(CubeType, Clone, Copy)]
pub struct PackedTileRoute {
    pub sequence: usize,
    pub q_block: usize,
    pub valid: bool,
}

/// Maps `CUBE_POS_X` (compact tile index) to `(sequence, local_q_block)` over `ends[0..batch]`.
///
/// # Assumptions
///
/// - `ends` is a rank-1 tensor of non-decreasing cumulative query counts with `ends.shape(0) >= 1`.
/// - `q_block_size >= 1`.
/// - `max_q_blocks` equals [`packed_max_q_blocks`]`(longest, queries, q_block_size)`.
///
/// # Guarantees
///
/// - Each active tile index in `0..active_tiles` maps bijectively to `(sequence, q_block)` with
///   `q_block < max_q_blocks`, ordered last-first within each sequence when `last_first` is true.
/// - Surplus cubes beyond `active_tiles` return `valid == false` and early-exit once
///   `prev_end >= last_end`.
/// - Respects `ends.stride(0)` and never overflows `u32` addition.
#[cube]
pub fn route_packed_tile(
    ends: &Tensor<u32>,
    queries: u32,
    max_q_blocks: u32,
    #[comptime] q_block_size: usize,
    #[comptime] last_first: bool,
) -> PackedTileRoute {
    let q_block_u32 = comptime!(q_block_size as u32);
    let num_sequences = ends.shape(0);

    let mut target_seq = 0usize;
    let mut target_q_block = 0usize;
    let mut found = false;

    if num_sequences > 0usize && queries > 0u32 && max_q_blocks > 0u32 {
        let stride = ends.stride(0);
        let last_end = ends[(num_sequences - 1usize) * stride].min(queries);
        let mut remaining = CUBE_POS_X;
        let mut prev_end = 0u32;
        let mut seq = 0usize;

        while seq < num_sequences && !found && prev_end < last_end {
            let end = ends[seq * stride].min(queries);
            let start = prev_end.min(end);
            prev_end = end;
            let len_q = end - start;
            let seq_tiles = len_q.div_ceil(q_block_u32).min(max_q_blocks);
            if remaining < seq_tiles {
                target_seq = seq;
                target_q_block = select_q_block(remaining, seq_tiles, last_first);
                found = true;
            } else {
                remaining -= seq_tiles;
            }
            seq += 1usize;
        }
    }

    PackedTileRoute {
        sequence: target_seq,
        q_block: target_q_block,
        valid: found,
    }
}

#[cube]
fn select_q_block(local: u32, seq_tiles: u32, #[comptime] last_first: bool) -> usize {
    if comptime!(last_first) {
        (seq_tiles - 1u32 - local) as usize
    } else {
        local as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::{ElemType, FloatKind, UIntKind};
    use cubecl::zspace::{Shape, Strides, shape};
    use cubek_test_utils::TestInput;

    #[cube(launch)]
    fn route_packed_tile_harness(
        ends: &Tensor<u32>,
        out_seq: &mut Tensor<u32>,
        out_q_block: &mut Tensor<u32>,
        out_valid: &mut Tensor<u32>,
        queries: u32,
        max_q_blocks: u32,
        #[comptime] q_block_size: usize,
        #[comptime] last_first: bool,
    ) {
        let route = route_packed_tile(ends, queries, max_q_blocks, q_block_size, last_first);
        let idx = CUBE_POS_X as usize;
        out_seq[idx] = route.sequence as u32;
        out_q_block[idx] = route.q_block as u32;
        out_valid[idx] = u32::cast_from(route.valid);
    }

    #[test]
    fn packed_query_tile_bound_never_underestimates() {
        for q_block in [1usize, 2, 4, 8, 16] {
            for total in 0usize..=12 {
                for batch in 0usize..=6 {
                    for longest in 0usize..=total.max(1) {
                        let bound = packed_query_tile_bound(total, batch, longest, q_block);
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
    fn packed_query_tile_bound_holds_for_single_and_serving_batches() {
        assert_eq!(packed_query_tile_bound(1024, 1, 1024, 32), 32);
        assert_eq!(packed_query_tile_bound(1024, 129, 1024, 32), 156);
        assert_eq!(packed_query_tile_bound(32, 129, 32, 32), 32);
        assert_eq!(packed_query_tile_bound(0, 129, 32, 32), 0);
    }

    fn static_dims(count: CubeCount) -> (u32, u32, u32) {
        match count {
            CubeCount::Static(x, y, z) => (x, y, z),
            CubeCount::Dynamic(_) => panic!("expected static cube count"),
        }
    }

    #[test]
    fn packed_query_cube_count_decides_compaction_from_hardware_and_savings() {
        let client = cubecl::test_device().client();
        let hw = Hardware::from_client(&client);
        let base = AttentionRoutineProblem::dense(
            (1, 32, 8),
            (32, 64),
            (128, 128),
            ElemType::Float(FloatKind::F16),
        );
        let dense_count = CubeCount::Static(1, 1, 8);

        // Non-packed stays untouched.
        let (count, compact) = packed_query_cube_count(&hw, &base, 32, 4, dense_count);
        assert_eq!((static_dims(count), compact), ((1, 1, 8), false));

        // Dense single-sequence packed batch (`max_tiles == by_longest`) does not compact.
        let single = AttentionRoutineProblem {
            packed_queries: true,
            packed_query_count: Some(1024),
            seq_q: 1024,
            ..base.clone()
        };
        let (count, compact) =
            packed_query_cube_count(&hw, &single, 32, 4, CubeCount::Static(32, 1, 8));
        assert_eq!((static_dims(count), compact), ((32, 1, 8), false));

        // Dense decode batch (`B = 128, longest = 1, total = 128`) does not compact (`128 == 128`).
        let decode = AttentionRoutineProblem {
            batch: 128,
            seq_q: 1,
            packed_queries: true,
            packed_query_count: Some(128),
            ..base.clone()
        };
        let (count, compact) =
            packed_query_cube_count(&hw, &decode, 32, 4, CubeCount::Static(1, 1, 1024));
        assert_eq!((static_dims(count), compact), ((1, 1, 1024), false));

        // Sparse serving batch (`B = 129, longest = 1024, total = 1024`) compacts `4128 -> 156`.
        let serving = AttentionRoutineProblem {
            batch: 129,
            seq_q: 1024,
            packed_queries: true,
            packed_query_count: Some(1024),
            ..base.clone()
        };
        let (count, compact) =
            packed_query_cube_count(&hw, &serving, 32, 4, CubeCount::Static(32, 1, 1032));
        assert_eq!((static_dims(count), compact), ((156, 1, 8), true));

        // Zero total queries compacts to 1 idle cube (`max_tiles.max(1)`).
        let empty = AttentionRoutineProblem {
            batch: 129,
            seq_q: 32,
            packed_queries: true,
            packed_query_count: Some(0),
            ..base
        };
        let (count, compact) =
            packed_query_cube_count(&hw, &empty, 32, 4, CubeCount::Static(1, 1, 1032));
        assert_eq!((static_dims(count), compact), ((1, 1, 8), true));
    }

    #[test]
    fn route_packed_tile_routes_in_order_last_first_and_strided_ends() {
        let client = cubecl::test_device().client();
        let u32_dtype = ElemType::UInt(UIntKind::U32);

        // Sequences: seq0=0, seq1=5 (2 tiles at q_block=4), seq2=0, seq3=1 (1 tile), seq4=9
        // (clamped to queries=13 -> len_q=7, capped at max_q_blocks=2 -> 2 tiles), seq5=0.
        // Stored with stride=2 by interleaving sentinel values (`999`) in odd slots.
        let strided_data: Vec<u32> = vec![0, 999, 5, 999, 5, 999, 6, 999, 20, 999, 20, 999];
        let ends_buf = client.create_from_slice(u32::as_bytes(&strided_data));
        let queries = 13u32;
        let max_q_blocks = packed_max_q_blocks(8, queries as usize, 4); // 2
        let tiles = 7usize; // 5 active + 2 surplus idle cubes

        for last_first in [false, true] {
            let out_seq = TestInput::builder(client.clone(), shape![tiles])
                .dtype(u32_dtype)
                .zeros()
                .generate_without_host_data();
            let out_q_block = TestInput::builder(client.clone(), shape![tiles])
                .dtype(u32_dtype)
                .zeros()
                .generate_without_host_data();
            let out_valid = TestInput::builder(client.clone(), shape![tiles])
                .dtype(u32_dtype)
                .zeros()
                .generate_without_host_data();

            // SAFETY: `strided_data` has 12 `u32` elements; shape [6] with stride [2] accesses
            // indices 0, 2, 4, 6, 8, 10, all in bounds.
            let ends_arg = unsafe {
                TensorArg::from_raw_parts(
                    ends_buf.clone(),
                    Strides::from([2usize]),
                    Shape::from([6usize]),
                )
            };

            route_packed_tile_harness::launch(
                &client,
                CubeCount::Static(tiles as u32, 1, 1),
                CubeDim::new_single(),
                ends_arg,
                out_seq.clone().binding().into_tensor_arg(),
                out_q_block.clone().binding().into_tensor_arg(),
                out_valid.clone().binding().into_tensor_arg(),
                queries,
                max_q_blocks,
                4usize,
                last_first,
            );

            let got_seq_bytes = client.read_one(out_seq.handle).expect("read seq");
            let got_qb_bytes = client.read_one(out_q_block.handle).expect("read q_block");
            let got_valid_bytes = client.read_one(out_valid.handle).expect("read valid");
            let got_seq = u32::from_bytes(&got_seq_bytes);
            let got_qb = u32::from_bytes(&got_qb_bytes);
            let got_valid = u32::from_bytes(&got_valid_bytes);

            let expected: Vec<(u32, u32, u32)> = if last_first {
                vec![
                    (1, 1, 1),
                    (1, 0, 1),
                    (3, 0, 1),
                    (4, 1, 1),
                    (4, 0, 1),
                    (0, 0, 0),
                    (0, 0, 0),
                ]
            } else {
                vec![
                    (1, 0, 1),
                    (1, 1, 1),
                    (3, 0, 1),
                    (4, 0, 1),
                    (4, 1, 1),
                    (0, 0, 0),
                    (0, 0, 0),
                ]
            };
            for (i, &(exp_seq, exp_qb, exp_valid)) in expected.iter().enumerate() {
                assert_eq!(
                    (got_seq[i], got_qb[i], got_valid[i]),
                    (exp_seq, exp_qb, exp_valid),
                    "last_first={last_first} tile={i}"
                );
            }
        }
    }
}
