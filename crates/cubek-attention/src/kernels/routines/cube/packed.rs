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
use cubecl::tile::Partitioning;
use cubek_microkernel::attention::Q;
use cubek_std::Hardware;

/// Compact `(tiles, g_blocks, kv_heads)` grid decisions for packed-query attention launches.
pub struct PackedQueryGrid;

impl PackedQueryGrid {
    /// Condition violated when a compact packed-query blueprint is dispatched without `query_ends`.
    pub const COMPACT_REQUIRES_QUERY_ENDS: &str =
        "a compact packed-query launch requires query_ends";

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

    /// Decides in Kernel Selection whether a packed-query launch should use the compact
    /// `(tiles, g_blocks, kv_heads)` cube grid instead of the dense `default_count`.
    ///
    /// Compaction is enabled only where `problem`'s queries lie end to end, the
    /// compact grid fits `hw.properties.hardware.max_cube_count`, and either:
    /// - `max_tiles < batch * ceil(longest / q_block)` (strictly fewer cubes, avoiding an
    ///   `O(batch)` scan when dense decode batches or `batch == 1` save zero cubes), or
    /// - `default_count`'s Z axis exceeds `max_z` while the compact grid fits.
    ///
    /// # Assumptions
    ///
    /// - `q_block >= 1` and `g_block >= 1`.
    pub fn cube_count(
        hw: &Hardware,
        problem: &AttentionRoutineProblem,
        q_block: usize,
        g_block: usize,
        default_count: CubeCount,
    ) -> (CubeCount, bool) {
        let QueryLayout::EndToEnd {
            total_count: total_queries,
        } = problem.queries
        else {
            return (default_count, false);
        };
        let by_longest = problem
            .batch_count
            .saturating_mul(problem.query_count.div_ceil(q_block));
        let max_tiles = Self::tile_bound(
            total_queries,
            problem.batch_count,
            problem.query_count,
            q_block,
        );
        let max_cube = hw.properties.hardware.max_cube_count;
        if by_longest == 0
            || !Self::should_compact(max_tiles, by_longest, &default_count, max_cube.2)
        {
            return (default_count, false);
        }
        let x = max_tiles.max(1);
        let g_blocks = problem.group_count.div_ceil(g_block);
        let kv_heads = problem.kv_head_count;
        if !Self::fits_hardware(x, g_blocks, kv_heads, max_cube) {
            return (default_count, false);
        }
        (
            CubeCount::Static(x as u32, g_blocks as u32, kv_heads as u32),
            true,
        )
    }
}

impl PackedQueryGrid {
    /// Tight upper bound on the number of non-empty `q_block`-sized query tiles any partition of
    /// `total_queries` queries across `batch` sequences (each of length at most `longest`) can
    /// span.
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

    fn should_compact(
        max_tiles: usize,
        by_longest: usize,
        default_count: &CubeCount,
        max_z: u32,
    ) -> bool {
        max_tiles < by_longest || Self::default_exceeds_z(default_count, max_z)
    }

    fn default_exceeds_z(default_count: &CubeCount, max_z: u32) -> bool {
        match *default_count {
            CubeCount::Static(_, _, z) => z > max_z,
            CubeCount::Dynamic(_) => false,
        }
    }

    fn fits_hardware(
        x: usize,
        g_blocks: usize,
        kv_heads: usize,
        (max_x, max_y, max_z): (u32, u32, u32),
    ) -> bool {
        x <= max_x as usize && g_blocks <= max_y as usize && kv_heads <= max_z as usize
    }
}

/// The `(sequence, q_block)` routed to a compact packed-query cube, or `valid == false` when this
/// cube lies past the actual active tile count for the current `ends`.
#[derive(CubeType, Clone, Copy)]
pub struct PackedTileRoute {
    pub sequence: usize,
    pub q_block: usize,
    pub valid: bool,
}

#[cube]
impl PackedTileRoute {
    /// Routes the current compact cube using `partitioning`'s `Q` traversal order and `query_ends`.
    ///
    /// # Assumptions
    ///
    /// - `query_ends` is `ComptimeOption::Some` (enforced by `dispatch` before launch).
    /// - `q_block_size >= 1`.
    /// - `max_q_blocks` equals [`PackedQueryGrid::max_q_blocks`]`(longest, queries, q_block_size)`.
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
    /// - `max_q_blocks` equals [`PackedQueryGrid::max_q_blocks`]`(longest, queries, q_block_size)`.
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
            *target_seq = seq;
            *target_q_block = select_q_block(remaining, seq_tiles, last_first);
            *found = true;
        } else {
            remaining -= seq_tiles;
        }
        seq += 1usize;
    }
}

/// Overflow-free `ceil(n / d)` for `u32` (assumes `d >= 1`).
#[cube]
fn ceil_div_u32(n: u32, d: u32) -> u32 {
    let nonzero = (n.max(1u32) - 1u32) / d + 1u32;
    select(n > 0u32, nonzero, 0u32)
}

#[cube]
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
    use cubecl::ir::{ElemType, FloatKind, UIntKind};
    use cubecl::zspace::{Shape, Strides, shape};
    use cubek_std::devices;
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
        let route = PackedTileRoute::route(ends, queries, max_q_blocks, q_block_size, last_first);
        let idx = CUBE_POS_X as usize;
        out_seq[idx] = route.sequence as u32;
        out_q_block[idx] = route.q_block as u32;
        out_valid[idx] = u32::cast_from(route.valid);
    }

    fn base_problem() -> AttentionRoutineProblem {
        AttentionRoutineProblem::dense(
            (1, 32, 8),
            (32, 64),
            (128, 128),
            ElemType::Float(FloatKind::F16),
        )
    }

    fn static_dims(count: CubeCount) -> (u32, u32, u32) {
        match count {
            CubeCount::Static(x, y, z) => (x, y, z),
            CubeCount::Dynamic(_) => panic!("expected static cube count"),
        }
    }

    #[test]
    fn tile_bound_never_underestimates_any_partition() {
        for q_block in [1usize, 2, 4, 8, 16] {
            for total in 0usize..=12 {
                for batch in 0usize..=6 {
                    for longest in 0usize..=total.max(1) {
                        let bound = PackedQueryGrid::tile_bound(total, batch, longest, q_block);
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
        assert_eq!(PackedQueryGrid::tile_bound(1024, 1, 1024, 32), 32);
        assert_eq!(PackedQueryGrid::tile_bound(1024, 129, 1024, 32), 156);
        assert_eq!(PackedQueryGrid::tile_bound(32, 129, 32, 32), 32);
        assert_eq!(PackedQueryGrid::tile_bound(0, 129, 32, 32), 0);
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
    fn cube_count_leaves_non_packed_unchanged() {
        let hw = devices::rtx_pro_6000();
        let (count, compact) =
            PackedQueryGrid::cube_count(&hw, &base_problem(), 32, 4, CubeCount::Static(1, 1, 8));
        assert_eq!((static_dims(count), compact), ((1, 1, 8), false));
    }

    #[test]
    fn cube_count_skips_compaction_when_single_sequence_saves_no_cubes() {
        let hw = devices::rtx_pro_6000();
        let single = AttentionRoutineProblem {
            queries: QueryLayout::EndToEnd { total_count: 1024 },
            query_count: 1024,
            ..base_problem()
        };
        let (count, compact) =
            PackedQueryGrid::cube_count(&hw, &single, 32, 4, CubeCount::Static(32, 1, 8));
        assert_eq!((static_dims(count), compact), ((32, 1, 8), false));
    }

    #[test]
    fn cube_count_skips_compaction_when_dense_decode_saves_no_cubes() {
        let hw = devices::rtx_pro_6000();
        let decode = AttentionRoutineProblem {
            batch_count: 128,
            query_count: 1,
            queries: QueryLayout::EndToEnd { total_count: 128 },
            ..base_problem()
        };
        let (count, compact) =
            PackedQueryGrid::cube_count(&hw, &decode, 32, 4, CubeCount::Static(1, 1, 1024));
        assert_eq!((static_dims(count), compact), ((1, 1, 1024), false));
    }

    #[test]
    fn cube_count_compacts_sparse_serving_batch() {
        let hw = devices::rtx_pro_6000();
        let serving = AttentionRoutineProblem {
            batch_count: 129,
            query_count: 1024,
            queries: QueryLayout::EndToEnd { total_count: 1024 },
            ..base_problem()
        };
        let (count, compact) =
            PackedQueryGrid::cube_count(&hw, &serving, 32, 4, CubeCount::Static(32, 1, 1032));
        assert_eq!((static_dims(count), compact), ((156, 1, 8), true));
    }

    #[test]
    fn cube_count_compacts_zero_total_queries_to_one_idle_cube() {
        let hw = devices::rtx_pro_6000();
        let empty = AttentionRoutineProblem {
            batch_count: 129,
            query_count: 32,
            queries: QueryLayout::EndToEnd { total_count: 0 },
            ..base_problem()
        };
        let (count, compact) =
            PackedQueryGrid::cube_count(&hw, &empty, 32, 4, CubeCount::Static(1, 1, 1032));
        assert_eq!((static_dims(count), compact), ((1, 1, 8), true));
    }

    #[test]
    fn cube_count_skips_compaction_when_batch_or_seq_q_is_zero() {
        let hw = devices::rtx_pro_6000();
        let empty = AttentionRoutineProblem {
            batch_count: 0,
            query_count: 32,
            queries: QueryLayout::EndToEnd { total_count: 0 },
            ..base_problem()
        };
        let (count, compact) =
            PackedQueryGrid::cube_count(&hw, &empty, 32, 4, CubeCount::Static(1, 1, 0));
        assert_eq!((static_dims(count), compact), ((1, 1, 0), false));
    }

    #[test]
    fn cube_count_compacts_when_default_z_exceeds_hardware_limit() {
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
        let (count, compact) = PackedQueryGrid::cube_count(
            &hw,
            &wide_decode,
            32,
            4,
            CubeCount::Static(1, 1, max_z.saturating_add(1)),
        );
        assert_eq!((static_dims(count), compact), ((max_z + 1, 1, 8), true));
    }

    #[test]
    fn cube_count_skips_compaction_when_compact_grid_exceeds_hardware_cap() {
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
        let (count, compact) =
            PackedQueryGrid::cube_count(&hw, &serving, 32, 4, CubeCount::Static(32, 1, 1032));
        assert_eq!((static_dims(count), compact), ((32, 1, 1032), false));
    }

    struct RouteCase<'a> {
        strided_data: &'a [u32],
        num_sequences: usize,
        stride: usize,
        queries: u32,
        max_q_blocks: u32,
        q_block_size: usize,
        tiles: usize,
        last_first: bool,
    }

    fn run_route_harness(case: RouteCase<'_>) -> Vec<(u32, u32, u32)> {
        let client = cubecl::test_device().client();
        let u32_dtype = ElemType::UInt(UIntKind::U32);
        let ends_buf = client.create_from_slice(u32::as_bytes(case.strided_data));
        let out_seq = TestInput::builder(client.clone(), shape![case.tiles])
            .dtype(u32_dtype)
            .zeros()
            .generate_without_host_data();
        let out_q_block = TestInput::builder(client.clone(), shape![case.tiles])
            .dtype(u32_dtype)
            .zeros()
            .generate_without_host_data();
        let out_valid = TestInput::builder(client.clone(), shape![case.tiles])
            .dtype(u32_dtype)
            .zeros()
            .generate_without_host_data();
        // SAFETY: caller provides `strided_data` covering `num_sequences` entries at `stride`.
        let ends_arg = unsafe {
            TensorArg::from_raw_parts(
                ends_buf,
                Strides::from([case.stride]),
                Shape::from([case.num_sequences]),
            )
        };
        route_packed_tile_harness::launch(
            &client,
            CubeCount::Static(case.tiles as u32, 1, 1),
            CubeDim::new_single(),
            ends_arg,
            out_seq.clone().binding().into_tensor_arg(),
            out_q_block.clone().binding().into_tensor_arg(),
            out_valid.clone().binding().into_tensor_arg(),
            case.queries,
            case.max_q_blocks,
            case.q_block_size,
            case.last_first,
        );
        let got_seq = u32::from_bytes(&client.read_one(out_seq.handle).expect("read seq")).to_vec();
        let got_qb =
            u32::from_bytes(&client.read_one(out_q_block.handle).expect("read q_block")).to_vec();
        let got_valid =
            u32::from_bytes(&client.read_one(out_valid.handle).expect("read valid")).to_vec();
        (0..case.tiles)
            .map(|i| (got_seq[i], got_qb[i], got_valid[i]))
            .collect()
    }

    #[test]
    fn route_maps_strided_ends_in_order() {
        let strided: Vec<u32> = vec![0, 999, 5, 999, 5, 999, 6, 999, 20, 999, 20, 999];
        let got = run_route_harness(RouteCase {
            strided_data: &strided,
            num_sequences: 6,
            stride: 2,
            queries: 13,
            max_q_blocks: 2,
            q_block_size: 4,
            tiles: 7,
            last_first: false,
        });
        assert_eq!(
            got,
            vec![
                (1, 0, 1),
                (1, 1, 1),
                (3, 0, 1),
                (4, 0, 1),
                (4, 1, 1),
                (0, 0, 0),
                (0, 0, 0),
            ]
        );
    }

    #[test]
    fn route_maps_strided_ends_last_first() {
        let strided: Vec<u32> = vec![0, 999, 5, 999, 5, 999, 6, 999, 20, 999, 20, 999];
        let got = run_route_harness(RouteCase {
            strided_data: &strided,
            num_sequences: 6,
            stride: 2,
            queries: 13,
            max_q_blocks: 2,
            q_block_size: 4,
            tiles: 7,
            last_first: true,
        });
        assert_eq!(
            got,
            vec![
                (1, 1, 1),
                (1, 0, 1),
                (3, 0, 1),
                (4, 1, 1),
                (4, 0, 1),
                (0, 0, 0),
                (0, 0, 0),
            ]
        );
    }

    #[test]
    fn route_returns_invalid_when_queries_is_zero() {
        let ends = [0u32, 4, 8];
        let got = run_route_harness(RouteCase {
            strided_data: &ends,
            num_sequences: 3,
            stride: 1,
            queries: 0,
            max_q_blocks: 1,
            q_block_size: 4,
            tiles: 2,
            last_first: false,
        });
        assert_eq!(got, vec![(0, 0, 0), (0, 0, 0)]);
    }

    #[test]
    fn route_does_not_overflow_u32_near_u32_max() {
        let ends = [u32::MAX];
        let got = run_route_harness(RouteCase {
            strided_data: &ends,
            num_sequences: 1,
            stride: 1,
            queries: u32::MAX,
            max_q_blocks: 2,
            q_block_size: 32,
            tiles: 3,
            last_first: false,
        });
        assert_eq!(got, vec![(0, 0, 1), (0, 1, 1), (0, 0, 0)]);
    }
}
