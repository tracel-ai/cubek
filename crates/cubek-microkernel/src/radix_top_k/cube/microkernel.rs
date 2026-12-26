use cubecl::tile::Tile;
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_std::algebra::{NanOrder, TopKOrder};

use crate::radix_top_k::base::{
    comes_before, encode_tile_at, fill_sentinel_slots, is_batcher_pair, next_power_of_two_usize,
    read_tile_candidate, read_u32_at, swap_flat_entries, write_ranked_shared, write_selected_slot,
};
use crate::radix_top_k::selector::RadixSelector;
use crate::radix_top_k::{OrderKey, RadixTopKWorkItem, SelectScan, Threshold};
use crate::reduce::ReduceWrites;

/// Executes cube-scope 256-bin radix-histogram top-`k` selection on one row window `input`,
/// writing the selected top-`k` elements to `out` (and `indices` when `ReduceWrites::Both`).
#[cube]
pub fn cube_radix_top_k_microkernel<In: Numeric, Out: Numeric, Idx: Numeric>(
    input: &Tile,
    out: &mut Tile,
    indices: &ComptimeOption<Tile>,
    k: u32,
    #[comptime] item: RadixTopKWorkItem,
    #[comptime] units: u32,
    #[comptime] scan: SelectScan,
    #[comptime] shared_rank_cap_count: usize,
) {
    let hist = Shared::<[Atomic<u32>]>::new_slice(256usize);
    let mut buf_a = Shared::<[u32]>::new_slice(256usize);
    let mut buf_b = Shared::<[u32]>::new_slice(scan.aux_words_count());
    let mut meta = Shared::<[u32]>::new_slice(4usize);

    // `k` and `slot_cap` are uniform across all units in the cube. Every `sync_cube()` below
    // executes uniformly across all units even when `k == 0` or `row_len == 0`.
    let slot_cap = out.flat::<Out, Const<1>>().shape();
    let target_k = select(k < slot_cap as u32, k, slot_cap as u32);

    if target_k > 0u32 {
        let selector = comptime!(RadixSelector::new(units, scan, item.nan_order));
        let outcome = selector
            .runtime()
            .select_tile::<In>(input, target_k, &hist, &mut buf_a, &mut buf_b, &mut meta);

        let k_eff = outcome.effective_k_count as usize;
        if k_eff > 0usize {
            match item.order {
                TopKOrder::Index => {
                    gather_index_order::<In, Out, Idx>(
                        input,
                        out,
                        indices,
                        &outcome.threshold,
                        &mut buf_a,
                        &mut buf_b,
                        &mut meta,
                        units,
                        scan,
                        item.nan_order,
                        item.writes,
                    );
                }
                TopKOrder::Score => {
                    gather_and_rank_score_order::<In, Out, Idx>(
                        input,
                        out,
                        indices,
                        &outcome.threshold,
                        k_eff,
                        &mut buf_a,
                        &mut buf_b,
                        &mut meta,
                        units,
                        scan,
                        item.nan_order,
                        item.writes,
                        shared_rank_cap_count,
                    );
                }
            }
        }

        if k > outcome.valid_count {
            fill_sentinel_slots::<Out, Idx>(out, indices, k_eff, slot_cap, units, item.writes);
        }
    }
    sync_cube();
}

/// Chunked prefix-compaction gather writing winners directly to `out` (and `indices`) in
/// ascending source-index order with deterministic lowest-index tie-breaking.
#[cube]
fn gather_index_order<In: Numeric, Out: Numeric, Idx: Numeric>(
    input: &Tile,
    out: &mut Tile,
    indices: &ComptimeOption<Tile>,
    threshold: &Threshold,
    buf_a: &mut Shared<[u32]>,
    buf_b: &mut Shared<[u32]>,
    meta: &mut Shared<[u32]>,
    #[comptime] units: u32,
    #[comptime] scan: SelectScan,
    #[comptime] nan_order: NanOrder,
    #[comptime] writes: ReduceWrites,
) {
    let window_len = input.flat::<In, Const<1>>().shape();
    let key_codec = comptime!(OrderKey::new(nan_order));
    let selector = comptime!(RadixSelector::new(units, scan, nan_order));

    let mut out_cursor = 0u32;
    let mut ties_taken = 0u32;
    for base in range_stepped(0usize, window_len, units as usize) {
        let pos = base + UNIT_POS as usize;
        let (in_bounds, val, key) = read_tile_candidate::<In>(input, pos, window_len, key_codec);

        let (keep, dst, next_ties, next_cursor) = selector.runtime().compact_chunk(
            in_bounds, key, threshold, ties_taken, out_cursor, buf_a, buf_b, meta,
        );
        if keep {
            write_selected_slot::<In, Out, Idx>(out, indices, dst, val, pos as u32, writes);
        }

        ties_taken = next_ties;
        out_cursor = next_cursor;
    }
    sync_storage();
}

/// Gathers winners and orders them descending by `(score, lowest index)`, using shared-memory
/// rank counting when `k_eff <= shared_rank_cap_count` and an in-place global-memory Batcher
/// odd-even merge sort when `k_eff > shared_rank_cap_count`.
#[cube]
fn gather_and_rank_score_order<In: Numeric, Out: Numeric, Idx: Numeric>(
    input: &Tile,
    out: &mut Tile,
    indices: &ComptimeOption<Tile>,
    threshold: &Threshold,
    k_eff: usize,
    buf_a: &mut Shared<[u32]>,
    buf_b: &mut Shared<[u32]>,
    meta: &mut Shared<[u32]>,
    #[comptime] units: u32,
    #[comptime] scan: SelectScan,
    #[comptime] nan_order: NanOrder,
    #[comptime] writes: ReduceWrites,
    #[comptime] shared_rank_cap_count: usize,
) {
    let cap = shared_rank_cap_count.max(1);
    let mut gathered_keys = Shared::<[u32]>::new_slice(cap);
    let mut gathered_vals = Shared::<[In]>::new_slice(cap);
    let mut gathered_idxs = Shared::<[u32]>::new_slice(cap);

    if k_eff <= shared_rank_cap_count {
        gather_to_shared::<In>(
            input,
            threshold,
            &mut gathered_keys,
            &mut gathered_vals,
            &mut gathered_idxs,
            buf_a,
            buf_b,
            meta,
            units,
            scan,
            nan_order,
        );
        sync_cube();
        write_ranked_shared::<In, Out, Idx>(
            out,
            indices,
            &gathered_keys,
            &gathered_vals,
            &gathered_idxs,
            k_eff,
            units,
            writes,
        );
    } else {
        gather_index_order::<In, Out, Idx>(
            input, out, indices, threshold, buf_a, buf_b, meta, units, scan, nan_order, writes,
        );
        sort_global_descending::<In, Out, Idx>(
            input, out, indices, k_eff, units, nan_order, writes,
        );
    }
}

/// Chunked prefix-compaction gather into shared staging buffers in ascending source-index order.
#[cube]
fn gather_to_shared<In: Numeric>(
    input: &Tile,
    threshold: &Threshold,
    gathered_keys: &mut Shared<[u32]>,
    gathered_vals: &mut Shared<[In]>,
    gathered_idxs: &mut Shared<[u32]>,
    buf_a: &mut Shared<[u32]>,
    buf_b: &mut Shared<[u32]>,
    meta: &mut Shared<[u32]>,
    #[comptime] units: u32,
    #[comptime] scan: SelectScan,
    #[comptime] nan_order: NanOrder,
) {
    let window_len = input.flat::<In, Const<1>>().shape();
    let key_codec = comptime!(OrderKey::new(nan_order));
    let selector = comptime!(RadixSelector::new(units, scan, nan_order));

    let mut out_cursor = 0u32;
    let mut ties_taken = 0u32;
    for base in range_stepped(0usize, window_len, units as usize) {
        let pos = base + UNIT_POS as usize;
        let (in_bounds, val, key) = read_tile_candidate::<In>(input, pos, window_len, key_codec);

        let (keep, dst, next_ties, next_cursor) = selector.runtime().compact_chunk(
            in_bounds, key, threshold, ties_taken, out_cursor, buf_a, buf_b, meta,
        );
        if keep {
            gathered_keys[dst] = key;
            gathered_vals[dst] = val;
            gathered_idxs[dst] = pos as u32;
        }

        ties_taken = next_ties;
        out_cursor = next_cursor;
    }
}

/// In-place parallel Batcher odd-even merge sort over global output slots `0..k_eff`, sorting
/// descending by `(OrderKey, lowest source index)` without touching any slot `>= k_eff`.
#[cube]
fn sort_global_descending<In: Numeric, Out: Numeric, Idx: Numeric>(
    input: &Tile,
    out: &mut Tile,
    indices: &ComptimeOption<Tile>,
    k_eff: usize,
    #[comptime] units: u32,
    #[comptime] nan_order: NanOrder,
    #[comptime] writes: ReduceWrites,
) {
    let key_codec = comptime!(OrderKey::new(nan_order));
    let m = next_power_of_two_usize(k_eff);
    let mut p = 1usize;
    while p < m {
        let mut k_step = p;
        while k_step >= 1usize {
            for a in range_stepped(UNIT_POS as usize, m, units as usize) {
                let b = a + k_step;
                if is_batcher_pair(a, b, p, k_step, k_eff) {
                    compare_swap_output_pair::<In, Out, Idx>(
                        input, out, indices, a, b, key_codec, writes,
                    );
                }
            }
            sync_storage();
            k_step >>= 1usize;
        }
        p <<= 1usize;
    }
}

#[cube]
fn should_swap_by_index<In: Numeric>(
    input: &Tile,
    ia: u32,
    ib: u32,
    #[comptime] key_codec: OrderKey,
) -> bool {
    let ka = encode_tile_at::<In>(input, ia as usize, key_codec);
    let kb = encode_tile_at::<In>(input, ib as usize, key_codec);
    comes_before(kb, ib, ka, ia)
}

#[cube]
fn compare_swap_both<In: Numeric, Out: Numeric, Idx: Numeric>(
    input: &Tile,
    out: &mut Tile,
    indices: &ComptimeOption<Tile>,
    a: usize,
    b: usize,
    #[comptime] key_codec: OrderKey,
) {
    #[comptime]
    if let ComptimeOption::Some(mut idx_tile) = indices.clone() {
        let ia = read_u32_at::<Idx>(&idx_tile, a);
        let ib = read_u32_at::<Idx>(&idx_tile, b);
        if should_swap_by_index::<In>(input, ia, ib, key_codec) {
            swap_flat_entries::<Out>(out, a, b);
            swap_flat_entries::<Idx>(&mut idx_tile, a, b);
        }
    }
}

#[cube]
fn compare_swap_output_pair<In: Numeric, Out: Numeric, Idx: Numeric>(
    input: &Tile,
    out: &mut Tile,
    indices: &ComptimeOption<Tile>,
    a: usize,
    b: usize,
    #[comptime] key_codec: OrderKey,
    #[comptime] writes: ReduceWrites,
) {
    match writes {
        ReduceWrites::Values => {
            if encode_tile_at::<Out>(&*out, b, key_codec)
                > encode_tile_at::<Out>(&*out, a, key_codec)
            {
                swap_flat_entries::<Out>(out, a, b);
            }
        }
        ReduceWrites::Indices => {
            let ia = read_u32_at::<Out>(&*out, a);
            let ib = read_u32_at::<Out>(&*out, b);
            if should_swap_by_index::<In>(input, ia, ib, key_codec) {
                swap_flat_entries::<Out>(out, a, b);
            }
        }
        ReduceWrites::Both => {
            compare_swap_both::<In, Out, Idx>(input, out, indices, a, b, key_codec);
        }
    }
}
