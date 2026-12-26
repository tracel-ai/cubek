use cubecl::tile::Tile;
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_std::algebra::{NanOrder, TopKOrder};

use crate::arrival::HypercubeArrivalGate;
use crate::radix_top_k::base::{
    fill_sentinel_slots, next_power_of_two_usize, value_sentinel, write_selected_slot,
};
use crate::radix_top_k::selector::RadixSelector;
use crate::radix_top_k::{OrderKey, RadixTopKWorkItem, SelectScan, Threshold};
use crate::reduce::ReduceWrites;

/// Executes hypercube-scope multi-cube radix top-`k`: each cube selects its slice's top-`k` into
/// `partials` and `partial_indices` in ascending original-index order, arrives on
/// `HypercubeArrivalGate`, and the last-arriving cube merges all `part_count` slices into `out`
/// (and `indices`) and resets `arrivals[counter]` to zero.
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn hypercube_radix_top_k_microkernel<In: Numeric, Out: Numeric, Idx: Numeric>(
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
    let buf_b_len = comptime!(match scan {
        SelectScan::Planes { .. } => 16usize,
        SelectScan::Shared => 256usize,
    });
    let mut buf_b = Shared::<[u32]>::new_slice(buf_b_len);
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
#[allow(clippy::too_many_arguments)]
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
    let k_part = outcome.effective_k as usize;
    let part_base = part * slot_cap;

    if k_part > 0usize {
        let view = input.flat::<In, Const<1>>();
        let window_len = view.shape();
        let key_codec = comptime!(OrderKey::new(nan_order));
        let mut part_vals = partials.flat_mut::<In, Const<1>>();
        let mut part_idxs = partial_indices.flat_mut::<u32, Const<1>>();

        let mut out_cursor = 0u32;
        let mut ties_taken = 0u32;
        let mut base = 0usize;
        while base < window_len {
            let pos = base + UNIT_POS as usize;
            let in_bounds = pos < window_len && view.is_in_bounds(pos);
            let mut val = In::from_int(0);
            let mut is_gt = 0u32;
            let mut is_eq = 0u32;
            if in_bounds {
                val = view.read_unchecked(pos).extract(0usize);
                let key = key_codec.runtime().encode::<In>(val);
                if key > outcome.threshold.key {
                    is_gt = 1u32;
                } else if key == outcome.threshold.key {
                    is_eq = 1u32;
                }
            }

            let eq_scan = selector.runtime().scan_units(is_eq, buf_a, buf_b, meta);
            let take_eq =
                is_eq == 1u32 && (ties_taken + eq_scan.exclusive < outcome.threshold.ties);
            let keep = select(is_gt == 1u32 || take_eq, 1u32, 0u32);
            let keep_scan = selector.runtime().scan_units(keep, buf_a, buf_b, meta);

            if keep == 1u32 {
                let dst = part_base + (out_cursor + keep_scan.exclusive) as usize;
                part_vals.write(dst, Vector::new(val));
                part_idxs.write(dst, Vector::new((part_origin + pos) as u32));
            }

            ties_taken += eq_scan.total;
            out_cursor += keep_scan.total;
            base += units as usize;
        }
    }

    // Mark unused slots `[k_part .. target_k)` in this slice's pool with sentinel `u32::MAX` so
    // the merge pass skips them cleanly.
    let mut part_vals = partials.flat_mut::<In, Const<1>>();
    let mut part_idxs = partial_indices.flat_mut::<u32, Const<1>>();
    let mut slot = k_part + UNIT_POS as usize;
    while slot < target_k as usize {
        part_vals.write(part_base + slot, Vector::new(value_sentinel::<In>()));
        part_idxs.write(part_base + slot, Vector::new(u32::MAX));
        slot += units as usize;
    }
    sync_cube();
}

/// Merges all `part_count` slices' partial pools (already in strictly ascending original-index
/// order across `p = 0..part_count`, `s = 0..target_k`) into `out` and `indices`.
#[cube]
#[allow(clippy::too_many_arguments)]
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

    let k_eff = outcome.effective_k as usize;
    if k_eff > 0usize {
        match comptime!(item.order) {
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
#[allow(clippy::too_many_arguments)]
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
    let val_view = partials.flat::<In, Const<1>>();
    let idx_view = partial_indices.flat::<u32, Const<1>>();
    let pool_len = part_count * per_part_slots;
    let key_codec = comptime!(OrderKey::new(nan_order));
    let selector = comptime!(RadixSelector::new(units, scan, nan_order));

    let mut out_cursor = 0u32;
    let mut ties_taken = 0u32;
    let mut base = 0usize;
    while base < pool_len {
        let flat_idx = base + UNIT_POS as usize;
        let mut val = In::from_int(0);
        let mut orig = u32::MAX.runtime();
        let mut is_gt = 0u32;
        let mut is_eq = 0u32;
        if flat_idx < pool_len {
            let p = flat_idx / per_part_slots;
            let s = flat_idx - p * per_part_slots;
            let tile_pos = p * slot_cap + s;
            orig = idx_view.read(tile_pos).extract(0usize);
            if orig != u32::MAX {
                val = val_view.read(tile_pos).extract(0usize);
                let key = key_codec.runtime().encode::<In>(val);
                if key > threshold.key {
                    is_gt = 1u32;
                } else if key == threshold.key {
                    is_eq = 1u32;
                }
            }
        }

        let eq_scan = selector.runtime().scan_units(is_eq, buf_a, buf_b, meta);
        let take_eq = is_eq == 1u32 && (ties_taken + eq_scan.exclusive < threshold.ties);
        let keep = select(is_gt == 1u32 || take_eq, 1u32, 0u32);
        let keep_scan = selector.runtime().scan_units(keep, buf_a, buf_b, meta);

        if keep == 1u32 {
            let dst = (out_cursor + keep_scan.exclusive) as usize;
            write_selected_slot::<In, Out, Idx>(out, indices, dst, val, orig, writes);
        }

        ties_taken += eq_scan.total;
        out_cursor += keep_scan.total;
        base += units as usize;
    }
    sync_cube();
}

#[cube]
#[allow(clippy::too_many_arguments)]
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
    let cap = comptime!(shared_rank_cap_count.max(1));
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

        let mut i = UNIT_POS as usize;
        while i < k_eff {
            let ki = gathered_keys[i];
            let mut rank = 0usize;
            for j in 0..k_eff {
                let kj = gathered_keys[j];
                if kj > ki || (kj == ki && j < i) {
                    rank += 1usize;
                }
            }
            write_selected_slot::<In, Out, Idx>(
                out,
                indices,
                rank,
                gathered_vals[i],
                gathered_idxs[i],
                writes,
            );
            i += units as usize;
        }
        sync_cube();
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
        let mut slot = UNIT_POS as usize;
        while slot < k_eff {
            let val = val_view.read(slot).extract(0usize);
            let orig = idx_view.read(slot).extract(0usize);
            write_selected_slot::<In, Out, Idx>(out, indices, slot, val, orig, writes);
            slot += units as usize;
        }
        sync_cube();
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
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
    let val_view = partials.flat::<In, Const<1>>();
    let idx_view = partial_indices.flat::<u32, Const<1>>();
    let pool_len = part_count * per_part_slots;
    let key_codec = comptime!(OrderKey::new(nan_order));
    let selector = comptime!(RadixSelector::new(units, scan, nan_order));

    let mut out_cursor = 0u32;
    let mut ties_taken = 0u32;
    let mut base = 0usize;
    while base < pool_len {
        let flat_idx = base + UNIT_POS as usize;
        let mut val = In::from_int(0);
        let mut key = 0u32;
        let mut orig = u32::MAX.runtime();
        let mut is_gt = 0u32;
        let mut is_eq = 0u32;
        if flat_idx < pool_len {
            let p = flat_idx / per_part_slots;
            let s = flat_idx - p * per_part_slots;
            let tile_pos = p * slot_cap + s;
            orig = idx_view.read(tile_pos).extract(0usize);
            if orig != u32::MAX {
                val = val_view.read(tile_pos).extract(0usize);
                key = key_codec.runtime().encode::<In>(val);
                if key > threshold.key {
                    is_gt = 1u32;
                } else if key == threshold.key {
                    is_eq = 1u32;
                }
            }
        }

        let eq_scan = selector.runtime().scan_units(is_eq, buf_a, buf_b, meta);
        let take_eq = is_eq == 1u32 && (ties_taken + eq_scan.exclusive < threshold.ties);
        let keep = select(is_gt == 1u32 || take_eq, 1u32, 0u32);
        let keep_scan = selector.runtime().scan_units(keep, buf_a, buf_b, meta);

        if keep == 1u32 {
            let dst = (out_cursor + keep_scan.exclusive) as usize;
            gathered_keys[dst] = key;
            gathered_vals[dst] = val;
            gathered_idxs[dst] = orig;
        }

        ties_taken += eq_scan.total;
        out_cursor += keep_scan.total;
        base += units as usize;
    }
}

/// Compacts selected winners from `partials`/`partial_indices` in-place into indices `0..k_eff`.
/// Safe because `dst = out_cursor + keep_before <= flat_idx <= tile_pos`, and all reads for a
/// chunk complete before `sync_cube()` precedes any writes for that chunk.
#[cube]
#[allow(clippy::too_many_arguments)]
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
    let mut val_mut = partials.flat_mut::<In, Const<1>>();
    let mut idx_mut = partial_indices.flat_mut::<u32, Const<1>>();
    let pool_len = part_count * per_part_slots;
    let key_codec = comptime!(OrderKey::new(nan_order));
    let selector = comptime!(RadixSelector::new(units, scan, nan_order));

    let mut out_cursor = 0u32;
    let mut ties_taken = 0u32;
    let mut base = 0usize;
    while base < pool_len {
        let flat_idx = base + UNIT_POS as usize;
        let mut val = In::from_int(0);
        let mut orig = u32::MAX.runtime();
        let mut is_gt = 0u32;
        let mut is_eq = 0u32;
        if flat_idx < pool_len {
            let p = flat_idx / per_part_slots;
            let s = flat_idx - p * per_part_slots;
            let tile_pos = p * slot_cap + s;
            orig = idx_mut.read(tile_pos).extract(0usize);
            if orig != u32::MAX {
                val = val_mut.read(tile_pos).extract(0usize);
                let key = key_codec.runtime().encode::<In>(val);
                if key > threshold.key {
                    is_gt = 1u32;
                } else if key == threshold.key {
                    is_eq = 1u32;
                }
            }
        }

        let eq_scan = selector.runtime().scan_units(is_eq, buf_a, buf_b, meta);
        let take_eq = is_eq == 1u32 && (ties_taken + eq_scan.exclusive < threshold.ties);
        let keep = select(is_gt == 1u32 || take_eq, 1u32, 0u32);
        let keep_scan = selector.runtime().scan_units(keep, buf_a, buf_b, meta);

        // `scan_units` ends with `sync_cube()`, guaranteeing all reads of this chunk have
        // completed before any unit writes to `dst <= flat_idx <= tile_pos`.
        if keep == 1u32 {
            let dst = (out_cursor + keep_scan.exclusive) as usize;
            val_mut.write(dst, Vector::new(val));
            idx_mut.write(dst, Vector::new(orig));
        }
        sync_cube();

        ties_taken += eq_scan.total;
        out_cursor += keep_scan.total;
        base += units as usize;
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
    let mut val_mut = partials.flat_mut::<In, Const<1>>();
    let mut idx_mut = partial_indices.flat_mut::<u32, Const<1>>();
    let m = next_power_of_two_usize(k_eff);
    let mut p = 1usize;
    while p < m {
        let mut k_step = p;
        while k_step >= 1usize {
            let mut a = UNIT_POS as usize;
            while a < m {
                let b = a + k_step;
                let same_block = (a / (p * 2usize)) == (b / (p * 2usize));
                let is_pair_start = if k_step == p {
                    (a & p) == 0usize
                } else {
                    ((a / k_step) & 1usize) == 1usize
                };
                if is_pair_start && same_block && b < k_eff {
                    let va = val_mut.read(a).extract(0usize);
                    let vb = val_mut.read(b).extract(0usize);
                    let ia = idx_mut.read(a).extract(0usize);
                    let ib = idx_mut.read(b).extract(0usize);
                    let ka = key_codec.runtime().encode::<In>(va);
                    let kb = key_codec.runtime().encode::<In>(vb);
                    if kb > ka || (kb == ka && ib < ia) {
                        val_mut.write(a, Vector::new(vb));
                        val_mut.write(b, Vector::new(va));
                        idx_mut.write(a, Vector::new(ib));
                        idx_mut.write(b, Vector::new(ia));
                    }
                }
                a += units as usize;
            }
            sync_cube();
            k_step >>= 1usize;
        }
        p <<= 1usize;
    }
}
