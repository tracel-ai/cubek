use cubecl::tile::Tile;
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_std::algebra::{NanOrder, TopKOrder};

use crate::radix_top_k::base::{fill_sentinel_slots, next_power_of_two_usize, write_selected_slot};
use crate::radix_top_k::selector::RadixSelector;
use crate::radix_top_k::{OrderKey, RadixTopKWorkItem, SelectScan, Threshold};
use crate::reduce::ReduceWrites;

/// Executes cube-scope 256-bin radix-histogram top-`k` selection on one row window `input`,
/// writing the selected top-`k` elements to `out` (and `indices` when `ReduceWrites::Both`).
#[cube]
#[allow(
    clippy::too_many_arguments,
    reason = "device radix top-k microkernel takes tiles, runtime k, and comptime configuration"
)]
pub(crate) fn cube_radix_top_k_microkernel<In: Numeric, Out: Numeric, Idx: Numeric>(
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
    let buf_b_len = comptime!(match scan {
        SelectScan::Planes { .. } => 16usize,
        SelectScan::Shared => 256usize,
    });
    let mut buf_b = Shared::<[u32]>::new_slice(buf_b_len);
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

        let k_eff = outcome.effective_k as usize;
        if k_eff > 0usize {
            match comptime!(item.order) {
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
#[allow(clippy::too_many_arguments)]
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
    let view = input.flat::<In, Const<1>>();
    let window_len = view.shape();
    let key_codec = comptime!(OrderKey::new(nan_order));
    let selector = comptime!(RadixSelector::new(units, scan, nan_order));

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
            if key > threshold.key {
                is_gt = 1u32;
            } else if key == threshold.key {
                is_eq = 1u32;
            }
        }

        let eq_scan = selector.runtime().scan_units(is_eq, buf_a, buf_b, meta);
        let take_eq = is_eq == 1u32 && (ties_taken + eq_scan.exclusive < threshold.ties);
        let keep = select(is_gt == 1u32 || take_eq, 1u32, 0u32);
        let keep_scan = selector.runtime().scan_units(keep, buf_a, buf_b, meta);

        if keep == 1u32 {
            let dst = (out_cursor + keep_scan.exclusive) as usize;
            write_selected_slot::<In, Out, Idx>(out, indices, dst, val, pos as u32, writes);
        }

        ties_taken += eq_scan.total;
        out_cursor += keep_scan.total;
        base += units as usize;
    }
    sync_cube();
}

/// Gathers winners and orders them descending by `(score, lowest index)`, using shared-memory
/// rank counting when `k_eff <= shared_rank_cap_count` and an in-place global-memory Batcher
/// odd-even merge sort when `k_eff > shared_rank_cap_count`.
#[cube]
#[allow(clippy::too_many_arguments)]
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
    let cap = comptime!(shared_rank_cap_count.max(1));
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
#[allow(clippy::too_many_arguments)]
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
    let view = input.flat::<In, Const<1>>();
    let window_len = view.shape();
    let key_codec = comptime!(OrderKey::new(nan_order));
    let selector = comptime!(RadixSelector::new(units, scan, nan_order));

    let mut out_cursor = 0u32;
    let mut ties_taken = 0u32;
    let mut base = 0usize;
    while base < window_len {
        let pos = base + UNIT_POS as usize;
        let in_bounds = pos < window_len && view.is_in_bounds(pos);
        let mut val = In::from_int(0);
        let mut key = 0u32;
        let mut is_gt = 0u32;
        let mut is_eq = 0u32;
        if in_bounds {
            val = view.read_unchecked(pos).extract(0usize);
            key = key_codec.runtime().encode::<In>(val);
            if key > threshold.key {
                is_gt = 1u32;
            } else if key == threshold.key {
                is_eq = 1u32;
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
            gathered_idxs[dst] = pos as u32;
        }

        ties_taken += eq_scan.total;
        out_cursor += keep_scan.total;
        base += units as usize;
    }
}

/// In-place parallel Batcher odd-even merge sort over global output slots `0..k_eff`, sorting
/// descending by `(OrderKey, lowest source index)` without touching any slot `>= k_eff`.
#[cube]
#[allow(clippy::too_many_arguments)]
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
                    compare_swap_output_pair::<In, Out, Idx>(
                        input, out, indices, a, b, key_codec, writes,
                    );
                }
                a += units as usize;
            }
            sync_cube();
            k_step >>= 1usize;
        }
        p <<= 1usize;
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn compare_swap_output_pair<In: Numeric, Out: Numeric, Idx: Numeric>(
    input: &Tile,
    out: &mut Tile,
    indices: &ComptimeOption<Tile>,
    a: usize,
    b: usize,
    #[comptime] key_codec: OrderKey,
    #[comptime] writes: ReduceWrites,
) {
    match comptime!(writes) {
        ReduceWrites::Values => {
            let mut out_mut = out.flat_mut::<Out, Const<1>>();
            let va = out_mut.read(a).extract(0usize);
            let vb = out_mut.read(b).extract(0usize);
            let ka = key_codec.runtime().encode::<Out>(va);
            let kb = key_codec.runtime().encode::<Out>(vb);
            if kb > ka {
                out_mut.write(a, Vector::new(vb));
                out_mut.write(b, Vector::new(va));
            }
        }
        ReduceWrites::Indices => {
            let in_view = input.flat::<In, Const<1>>();
            let mut out_mut = out.flat_mut::<Out, Const<1>>();
            let raw_a = out_mut.read(a).extract(0usize);
            let raw_b = out_mut.read(b).extract(0usize);
            let ia = u32::cast_from(raw_a);
            let ib = u32::cast_from(raw_b);
            let ka = key_codec
                .runtime()
                .encode::<In>(in_view.read(ia as usize).extract(0usize));
            let kb = key_codec
                .runtime()
                .encode::<In>(in_view.read(ib as usize).extract(0usize));
            if kb > ka || (kb == ka && ib < ia) {
                out_mut.write(a, Vector::new(raw_b));
                out_mut.write(b, Vector::new(raw_a));
            }
        }
        ReduceWrites::Both => {
            let in_view = input.flat::<In, Const<1>>();
            let mut out_mut = out.flat_mut::<Out, Const<1>>();
            let va = out_mut.read(a).extract(0usize);
            let vb = out_mut.read(b).extract(0usize);
            #[comptime]
            if let ComptimeOption::Some(mut idx_tile) = indices.clone() {
                let mut idx_mut = idx_tile.flat_mut::<Idx, Const<1>>();
                let raw_ia = idx_mut.read(a).extract(0usize);
                let raw_ib = idx_mut.read(b).extract(0usize);
                let ia = u32::cast_from(raw_ia);
                let ib = u32::cast_from(raw_ib);
                let ka = key_codec
                    .runtime()
                    .encode::<In>(in_view.read(ia as usize).extract(0usize));
                let kb = key_codec
                    .runtime()
                    .encode::<In>(in_view.read(ib as usize).extract(0usize));
                if kb > ka || (kb == ka && ib < ia) {
                    out_mut.write(a, Vector::new(vb));
                    out_mut.write(b, Vector::new(va));
                    idx_mut.write(a, Vector::new(raw_ib));
                    idx_mut.write(b, Vector::new(raw_ia));
                }
            }
        }
    }
}
