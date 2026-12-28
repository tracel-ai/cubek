use cubecl::tile::Tile;
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_std::algebra::{NanOrder, TopKOrder};

use crate::arrival::HypercubeArrivalGate;
use crate::radix_top_k::base::{
    comes_before, encode_tile_at, fill_sentinel_slots, is_batcher_pair, next_power_of_two_usize,
    read_tile_candidate, read_u32_at, swap_flat_entries, value_sentinel, write_cast,
    write_ranked_shared, write_selected_slot,
};
use crate::radix_top_k::selector::RadixSelector;
use crate::radix_top_k::{OrderKey, RadixTopKWorkItem, SelectScan, Threshold};
use crate::reduce::ReduceWrites;

/// Executes hypercube-scope multi-cube radix top-`k`: each cube selects its slice's top-`k` into
/// `partials` and `partial_indices` in ascending original-index order, arrives on
/// `HypercubeArrivalGate`, and the last-arriving cube merges all `part_count` slices into `out`
/// (and `indices`) and resets `arrivals[counter]` to zero.
#[cube]
pub fn hypercube_radix_top_k_microkernel<In: Numeric, Out: Numeric, Idx: Numeric>(
    input: &Tile,
    out: &mut Tile,
    indices: &ComptimeOption<Tile>,
    partials: &mut Tile,
    partial_indices: &mut Tile,
    arrivals: &[Atomic<u32>],
    counter: usize,
    part: usize,
    part_count: usize,
    part_origin: usize,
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
    let mut arrival_scratch = Shared::<[u32]>::new_slice(1usize);

    let slot_cap = out.flat::<Out, Const<1>>().shape();
    let target_k = select(k < slot_cap as u32, k, slot_cap as u32);

    // Phase 1: Per-slice local radix selection in ascending original-index order into this
    // slice's dedicated partial slots `[part * slot_cap .. part * slot_cap + target_k)`.
    if target_k > 0u32 {
        select_slice_to_partials::<In>(
            input,
            partials,
            partial_indices,
            part,
            slot_cap,
            part_origin,
            target_k,
            &hist,
            &mut buf_a,
            &mut buf_b,
            &mut meta,
            units,
            scan,
            item.nan_order,
        );
    }

    // Phase 2: Cross-cube arrival synchronization (uniform across every unit of every cube, even
    // when `k == 0`, so arrival counters always reset cleanly).
    let gate = HypercubeArrivalGate {};
    let is_last = gate.arrive(arrivals, counter, part_count, &mut arrival_scratch);

    // Phase 3: Last-arriving cube merges all `part_count` slices' partial pools and resets the
    // arrival counter after all units finish reading the peer slices' partials.
    if is_last {
        if target_k > 0u32 {
            merge_partials_to_output::<In, Out, Idx>(
                out,
                indices,
                partials,
                partial_indices,
                part_count,
                slot_cap,
                k,
                target_k,
                &hist,
                &mut buf_a,
                &mut buf_b,
                &mut meta,
                item,
                units,
                scan,
                shared_rank_cap_count,
            );
        }
        sync_cube();
        gate.reset(arrivals, counter, part_count);
    }
}

/// Selects this cube's slice top-`target_k` in ascending original-index order into
/// `partials[part * slot_cap ..]` and `partial_indices[part * slot_cap ..]`, marking any unfilled
/// slots up to `target_k` with `u32::MAX`.
#[cube]
fn select_slice_to_partials<In: Numeric>(
    input: &Tile,
    partials: &mut Tile,
    partial_indices: &mut Tile,
    part: usize,
    slot_cap: usize,
    part_origin: usize,
    target_k: u32,
    hist: &Shared<[Atomic<u32>]>,
    buf_a: &mut Shared<[u32]>,
    buf_b: &mut Shared<[u32]>,
    meta: &mut Shared<[u32]>,
    #[comptime] units: u32,
    #[comptime] scan: SelectScan,
    #[comptime] nan_order: NanOrder,
) {
    let selector = comptime!(RadixSelector::new(units, scan, nan_order));
    let outcome = selector
        .runtime()
        .select_tile::<In>(input, target_k, hist, buf_a, buf_b, meta);
    let k_part = outcome.effective_k_count as usize;
    let part_base = part * slot_cap;

    let mut part_vals = partials.flat_mut::<In, Const<1>>();
    let mut part_idxs = partial_indices.flat_mut::<u32, Const<1>>();

    if k_part > 0usize {
        let window_len = input.flat::<In, Const<1>>().shape();
        let key_codec = comptime!(OrderKey::new(nan_order));

        let mut out_cursor = 0u32;
        let mut ties_taken = 0u32;
        for base in range_stepped(0usize, window_len, units as usize) {
            let pos = base + UNIT_POS as usize;
            let (in_bounds, val, key) =
                read_tile_candidate::<In>(input, pos, window_len, key_codec);

            let (keep, dst, next_ties, next_cursor) = selector.runtime().compact_chunk(
                in_bounds,
                key,
                &outcome.threshold,
                ties_taken,
                out_cursor,
                buf_a,
                buf_b,
                meta,
            );
            if keep {
                part_vals.write(part_base + dst, Vector::new(val));
                part_idxs.write(part_base + dst, Vector::new((part_origin + pos) as u32));
            }

            ties_taken = next_ties;
            out_cursor = next_cursor;
        }
    }

    // Mark unused slots `[k_part .. target_k)` in this slice's pool with sentinel `u32::MAX` so
    // the merge pass skips them cleanly.
    for slot in range_stepped(
        k_part + UNIT_POS as usize,
        target_k as usize,
        units as usize,
    ) {
        part_vals.write(part_base + slot, Vector::new(value_sentinel::<In>()));
        part_idxs.write(part_base + slot, Vector::new(u32::MAX));
    }
    sync_storage();
}

/// Merges all `part_count` slices' partial pools (already in strictly ascending original-index
/// order across `p = 0..part_count`, `s = 0..target_k`) into `out` and `indices`.
#[cube]
fn merge_partials_to_output<In: Numeric, Out: Numeric, Idx: Numeric>(
    out: &mut Tile,
    indices: &ComptimeOption<Tile>,
    partials: &mut Tile,
    partial_indices: &mut Tile,
    part_count: usize,
    slot_cap: usize,
    k: u32,
    target_k: u32,
    hist: &Shared<[Atomic<u32>]>,
    buf_a: &mut Shared<[u32]>,
    buf_b: &mut Shared<[u32]>,
    meta: &mut Shared<[u32]>,
    #[comptime] item: RadixTopKWorkItem,
    #[comptime] units: u32,
    #[comptime] scan: SelectScan,
    #[comptime] shared_rank_cap_count: usize,
) {
    let per_part_slots = target_k as usize;
    let selector = comptime!(RadixSelector::new(units, scan, item.nan_order));
    let outcome = selector.runtime().select_pool::<In>(
        &*partials,
        &*partial_indices,
        part_count,
        slot_cap,
        per_part_slots,
        target_k,
        hist,
        buf_a,
        buf_b,
        meta,
    );

    let k_eff = outcome.effective_k_count as usize;
    if k_eff > 0usize {
        match item.order {
            TopKOrder::Index => {
                gather_pool_index_order::<In, Out, Idx>(
                    &*partials,
                    &*partial_indices,
                    out,
                    indices,
                    part_count,
                    slot_cap,
                    per_part_slots,
                    &outcome.threshold,
                    buf_a,
                    buf_b,
                    meta,
                    units,
                    scan,
                    item.nan_order,
                    item.writes,
                );
            }
            TopKOrder::Score => {
                gather_and_rank_pool_score_order::<In, Out, Idx>(
                    partials,
                    partial_indices,
                    out,
                    indices,
                    part_count,
                    slot_cap,
                    per_part_slots,
                    &outcome.threshold,
                    k_eff,
                    buf_a,
                    buf_b,
                    meta,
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
    sync_cube();
}

#[cube]
fn read_pool_candidate<In: Numeric>(
    partials: &Tile,
    partial_indices: &Tile,
    flat_idx: usize,
    pool_len: usize,
    per_part_slots: usize,
    slot_cap: usize,
    #[comptime] key_codec: OrderKey,
) -> (bool, In, u32, u32) {
    let val_view = partials.flat::<In, Const<1>>();
    let idx_view = partial_indices.flat::<u32, Const<1>>();
    let mut val = In::from_int(0);
    let mut key = 0u32;
    let mut orig = u32::MAX.runtime();
    if flat_idx < pool_len {
        let p = flat_idx / per_part_slots;
        let s = flat_idx - p * per_part_slots;
        let tile_pos = p * slot_cap + s;
        orig = idx_view.read(tile_pos).extract(0usize);
        if orig != u32::MAX {
            val = val_view.read(tile_pos).extract(0usize);
            key = key_codec.runtime().encode::<In>(val);
        }
    }
    (orig != u32::MAX, val, key, orig)
}

#[cube]
fn gather_pool_index_order<In: Numeric, Out: Numeric, Idx: Numeric>(
    partials: &Tile,
    partial_indices: &Tile,
    out: &mut Tile,
    indices: &ComptimeOption<Tile>,
    part_count: usize,
    slot_cap: usize,
    per_part_slots: usize,
    threshold: &Threshold,
    buf_a: &mut Shared<[u32]>,
    buf_b: &mut Shared<[u32]>,
    meta: &mut Shared<[u32]>,
    #[comptime] units: u32,
    #[comptime] scan: SelectScan,
    #[comptime] nan_order: NanOrder,
    #[comptime] writes: ReduceWrites,
) {
    let pool_len = part_count * per_part_slots;
    let key_codec = comptime!(OrderKey::new(nan_order));
    let selector = comptime!(RadixSelector::new(units, scan, nan_order));

    let mut out_cursor = 0u32;
    let mut ties_taken = 0u32;
    for base in range_stepped(0usize, pool_len, units as usize) {
        let (valid, val, key, orig) = read_pool_candidate::<In>(
            partials,
            partial_indices,
            base + UNIT_POS as usize,
            pool_len,
            per_part_slots,
            slot_cap,
            key_codec,
        );
        let (keep, dst, next_ties, next_cursor) = selector.runtime().compact_chunk(
            valid, key, threshold, ties_taken, out_cursor, buf_a, buf_b, meta,
        );
        if keep {
            write_selected_slot::<In, Out, Idx>(out, indices, dst, val, orig, writes);
        }
        ties_taken = next_ties;
        out_cursor = next_cursor;
    }
    sync_cube();
}

#[cube]
fn gather_and_rank_pool_score_order<In: Numeric, Out: Numeric, Idx: Numeric>(
    partials: &mut Tile,
    partial_indices: &mut Tile,
    out: &mut Tile,
    indices: &ComptimeOption<Tile>,
    part_count: usize,
    slot_cap: usize,
    per_part_slots: usize,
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
        gather_pool_to_shared::<In>(
            &*partials,
            &*partial_indices,
            part_count,
            slot_cap,
            per_part_slots,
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
        // Compact winners in-place into `partials[0..k_eff]` and `partial_indices[0..k_eff]`,
        // run Batcher's odd-even merge sort in-place on `(partials, partial_indices)`, and copy
        // the sorted results out to `out` (and `indices`).
        compact_pool_in_place::<In>(
            partials,
            partial_indices,
            part_count,
            slot_cap,
            per_part_slots,
            threshold,
            buf_a,
            buf_b,
            meta,
            units,
            scan,
            nan_order,
        );
        sort_partials_descending::<In>(partials, partial_indices, k_eff, units, nan_order);

        let val_view = partials.flat::<In, Const<1>>();
        let idx_view = partial_indices.flat::<u32, Const<1>>();
        for slot in range_stepped(UNIT_POS as usize, k_eff, units as usize) {
            let val = val_view.read(slot).extract(0usize);
            let orig = idx_view.read(slot).extract(0usize);
            write_selected_slot::<In, Out, Idx>(out, indices, slot, val, orig, writes);
        }
        sync_cube();
    }
}

#[cube]
fn gather_pool_to_shared<In: Numeric>(
    partials: &Tile,
    partial_indices: &Tile,
    part_count: usize,
    slot_cap: usize,
    per_part_slots: usize,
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
    let pool_len = part_count * per_part_slots;
    let key_codec = comptime!(OrderKey::new(nan_order));
    let selector = comptime!(RadixSelector::new(units, scan, nan_order));

    let mut out_cursor = 0u32;
    let mut ties_taken = 0u32;
    for base in range_stepped(0usize, pool_len, units as usize) {
        let (valid, val, key, orig) = read_pool_candidate::<In>(
            partials,
            partial_indices,
            base + UNIT_POS as usize,
            pool_len,
            per_part_slots,
            slot_cap,
            key_codec,
        );
        let (keep, dst, next_ties, next_cursor) = selector.runtime().compact_chunk(
            valid, key, threshold, ties_taken, out_cursor, buf_a, buf_b, meta,
        );
        if keep {
            gathered_keys[dst] = key;
            gathered_vals[dst] = val;
            gathered_idxs[dst] = orig;
        }
        ties_taken = next_ties;
        out_cursor = next_cursor;
    }
}

/// Compacts selected winners from `partials`/`partial_indices` in-place into indices `0..k_eff`.
/// Safe because `dst = out_cursor + keep_before <= flat_idx <= tile_pos`, all reads for a chunk
/// complete before `scan_units`'s `sync_cube()` precedes any writes for that chunk, and
/// `sync_storage()` makes global writes visible before the next chunk or sort pass reads them.
#[cube]
fn compact_pool_in_place<In: Numeric>(
    partials: &mut Tile,
    partial_indices: &mut Tile,
    part_count: usize,
    slot_cap: usize,
    per_part_slots: usize,
    threshold: &Threshold,
    buf_a: &mut Shared<[u32]>,
    buf_b: &mut Shared<[u32]>,
    meta: &mut Shared<[u32]>,
    #[comptime] units: u32,
    #[comptime] scan: SelectScan,
    #[comptime] nan_order: NanOrder,
) {
    let pool_len = part_count * per_part_slots;
    let key_codec = comptime!(OrderKey::new(nan_order));
    let selector = comptime!(RadixSelector::new(units, scan, nan_order));

    let mut out_cursor = 0u32;
    let mut ties_taken = 0u32;
    for base in range_stepped(0usize, pool_len, units as usize) {
        let (valid, val, key, orig) = read_pool_candidate::<In>(
            &*partials,
            &*partial_indices,
            base + UNIT_POS as usize,
            pool_len,
            per_part_slots,
            slot_cap,
            key_codec,
        );
        let (keep, dst, next_ties, next_cursor) = selector.runtime().compact_chunk(
            valid, key, threshold, ties_taken, out_cursor, buf_a, buf_b, meta,
        );

        // `scan_units` ends with `sync_cube()`, guaranteeing all reads of this chunk have
        // completed before any unit writes to `dst <= flat_idx <= tile_pos`.
        if keep {
            write_cast::<In, In>(partials, dst, val);
            write_cast::<u32, u32>(partial_indices, dst, orig);
        }
        sync_storage();

        ties_taken = next_ties;
        out_cursor = next_cursor;
    }
}

/// In-place parallel Batcher odd-even merge sort on `(partials[0..k_eff], partial_indices[0..k_eff])`
/// descending by `(OrderKey, lowest original index)`.
#[cube]
fn sort_partials_descending<In: Numeric>(
    partials: &mut Tile,
    partial_indices: &mut Tile,
    k_eff: usize,
    #[comptime] units: u32,
    #[comptime] nan_order: NanOrder,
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
                    let ka = encode_tile_at::<In>(&*partials, a, key_codec);
                    let kb = encode_tile_at::<In>(&*partials, b, key_codec);
                    let ia = read_u32_at::<u32>(&*partial_indices, a);
                    let ib = read_u32_at::<u32>(&*partial_indices, b);
                    if comes_before(kb, ib, ka, ia) {
                        swap_flat_entries::<In>(partials, a, b);
                        swap_flat_entries::<u32>(partial_indices, a, b);
                    }
                }
            }
            sync_storage();
            k_step >>= 1usize;
        }
        p <<= 1usize;
    }
}
