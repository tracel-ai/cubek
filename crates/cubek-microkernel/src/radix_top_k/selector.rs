use cubecl::tile::Tile;
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};
use cubek_std::algebra::NanOrder;

use crate::radix_top_k::{OrderKey, SelectScan, Threshold};

/// Selection outcome produced by [`RadixSelector`], pairing the threshold key and tie budget with
/// the observed valid element count and effective `k`.
#[derive(CubeType, Clone, Copy, Debug)]
pub struct SelectOutcome {
    /// Threshold key and tie budget for `effective_k_count` elements (all zero when
    /// `effective_k_count == 0`).
    pub threshold: Threshold,
    /// Total valid in-bounds elements counted on pass 0.
    pub valid_count: u32,
    /// Effective selection count `min(target_k, valid_count)`.
    pub effective_k_count: u32,
}

/// Exclusive prefix-scan result for one unit across a cube-wide chunk of `units` elements.
#[derive(CubeType, Clone, Copy, Debug)]
pub struct UnitScan {
    /// Sum of values from units `0..UNIT_POS`.
    pub exclusive: u32,
    /// Total sum across all units `0..units`.
    pub total: u32,
}

/// Behavior struct performing 256-bin MSB-first radix selection and cube-wide exclusive prefix
/// scans over shared memory.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RadixSelector {
    #[cube(comptime)]
    units_count: u32,
    #[cube(comptime)]
    scan: SelectScan,
    #[cube(comptime)]
    nan_order: NanOrder,
}

impl RadixSelector {
    /// Creates a radix selector configured for `units_count` units per cube, `scan`, and
    /// `nan_order`.
    pub const fn new(units_count: u32, scan: SelectScan, nan_order: NanOrder) -> Self {
        Self {
            units_count,
            scan,
            nan_order,
        }
    }

    /// Bytes of shared memory required by the histogram, scan buffers, and broadcast metadata.
    pub const fn shared_memory_bytes(&self) -> usize {
        // `hist` (256 u32) + `buf_a` (256 u32) + `buf_b` (256 u32 for Shared, or 16 u32 for
        // Planes) + `meta` (4 u32).
        (256 + 256 + self.scan.aux_words_count() + 4) * size_of::<u32>()
    }
}

#[cube]
impl RadixSelector {
    /// Selects the `k`-th largest threshold over all in-bounds elements of `input` (a flat 1-D row
    /// or slice window), returning both the threshold and the observed valid element count.
    #[allow(clippy::too_many_arguments)]
    pub fn select_tile<In: Numeric>(
        &self,
        input: &Tile,
        target_k: u32,
        hist: &Shared<[Atomic<u32>]>,
        buf_a: &mut Shared<[u32]>,
        buf_b: &mut Shared<[u32]>,
        meta: &mut Shared<[u32]>,
    ) -> SelectOutcome {
        let in_elem = elem_type_of::<In>();
        let passes = comptime!(OrderKey::pass_count(in_elem));
        let key_codec = comptime!(OrderKey::new(self.nan_order));
        let view = input.flat::<In, Const<1>>();
        let window_len = view.shape();

        let mut prefix = 0u32;
        let mut prefix_mask = 0u32;
        let mut kept_above = 0u32;
        let mut valid_count = 0u32;
        let mut effective_k = 0u32;
        let mut remaining = 0u32;

        #[unroll]
        for pass in 0..passes {
            let shift = 24u32 - pass * 8u32;
            clear_histogram(hist, self.units_count);
            sync_cube();

            for idx in range_stepped(UNIT_POS as usize, window_len, self.units_count as usize) {
                if view.is_in_bounds(idx) {
                    let key = key_codec
                        .runtime()
                        .encode::<In>(view.read_unchecked(idx).extract(0usize));
                    accumulate_key_bin(hist, key, prefix, prefix_mask, shift);
                }
            }
            sync_cube();

            let (next_prefix, next_mask, next_kept, next_valid, next_eff, next_rem) =
                resolve_radix_pass(
                    hist,
                    buf_a,
                    buf_b,
                    meta,
                    target_k,
                    prefix,
                    prefix_mask,
                    kept_above,
                    valid_count,
                    effective_k,
                    remaining,
                    pass,
                    shift,
                    self.units_count,
                    self.scan,
                );
            prefix = next_prefix;
            prefix_mask = next_mask;
            kept_above = next_kept;
            valid_count = next_valid;
            effective_k = next_eff;
            remaining = next_rem;
        }

        SelectOutcome {
            threshold: Threshold {
                key: prefix,
                kept_count: kept_above,
                ties_count: remaining,
            },
            valid_count,
            effective_k_count: effective_k,
        }
    }

    /// Selects the `k`-th largest threshold over a multi-slice partial pool laid out as
    /// `part_count` slices of `slot_cap` entries (`partials[p * slot_cap + s]`, valid iff
    /// `partial_indices[p * slot_cap + s] != u32::MAX`).
    #[allow(clippy::too_many_arguments)]
    pub fn select_pool<In: Numeric>(
        &self,
        partials: &Tile,
        partial_indices: &Tile,
        part_count: usize,
        slot_cap: usize,
        per_part_slots: usize,
        target_k: u32,
        hist: &Shared<[Atomic<u32>]>,
        buf_a: &mut Shared<[u32]>,
        buf_b: &mut Shared<[u32]>,
        meta: &mut Shared<[u32]>,
    ) -> SelectOutcome {
        let in_elem = elem_type_of::<In>();
        let passes = comptime!(OrderKey::pass_count(in_elem));
        let key_codec = comptime!(OrderKey::new(self.nan_order));
        let val_view = partials.flat::<In, Const<1>>();
        let idx_view = partial_indices.flat::<u32, Const<1>>();
        let pool_len = part_count * per_part_slots;

        let mut prefix = 0u32;
        let mut prefix_mask = 0u32;
        let mut kept_above = 0u32;
        let mut valid_count = 0u32;
        let mut effective_k = 0u32;
        let mut remaining = 0u32;

        #[unroll]
        for pass in 0..passes {
            let shift = 24u32 - pass * 8u32;
            clear_histogram(hist, self.units_count);
            sync_cube();

            for flat_idx in range_stepped(UNIT_POS as usize, pool_len, self.units_count as usize) {
                let p = flat_idx / per_part_slots;
                let s = flat_idx - p * per_part_slots;
                let tile_pos = p * slot_cap + s;
                if idx_view.read(tile_pos).extract(0usize) != u32::MAX {
                    let key = key_codec
                        .runtime()
                        .encode::<In>(val_view.read(tile_pos).extract(0usize));
                    accumulate_key_bin(hist, key, prefix, prefix_mask, shift);
                }
            }
            sync_cube();

            let (next_prefix, next_mask, next_kept, next_valid, next_eff, next_rem) =
                resolve_radix_pass(
                    hist,
                    buf_a,
                    buf_b,
                    meta,
                    target_k,
                    prefix,
                    prefix_mask,
                    kept_above,
                    valid_count,
                    effective_k,
                    remaining,
                    pass,
                    shift,
                    self.units_count,
                    self.scan,
                );
            prefix = next_prefix;
            prefix_mask = next_mask;
            kept_above = next_kept;
            valid_count = next_valid;
            effective_k = next_eff;
            remaining = next_rem;
        }

        SelectOutcome {
            threshold: Threshold {
                key: prefix,
                kept_count: kept_above,
                ties_count: remaining,
            },
            valid_count,
            effective_k_count: effective_k,
        }
    }

    /// Classifies one unit's candidate against `threshold` and runs the cube-wide tie and keep
    /// compaction scans, returning `(keep, dst_slot, next_ties_taken, next_out_cursor)`.
    #[allow(clippy::too_many_arguments)]
    pub fn compact_chunk(
        &self,
        valid: bool,
        key: u32,
        threshold: &Threshold,
        ties_taken: u32,
        out_cursor: u32,
        buf_a: &mut Shared<[u32]>,
        buf_b: &mut Shared<[u32]>,
        meta: &mut Shared<[u32]>,
    ) -> (bool, usize, u32, u32) {
        let is_gt = select(valid && key > threshold.key, 1u32, 0u32);
        let is_eq = select(valid && key == threshold.key, 1u32, 0u32);
        let eq_scan = self.scan_units(is_eq, buf_a, buf_b, meta);
        let take_eq = is_eq == 1u32 && (ties_taken + eq_scan.exclusive < threshold.ties_count);
        let keep = select(is_gt == 1u32 || take_eq, 1u32, 0u32);
        let keep_scan = self.scan_units(keep, buf_a, buf_b, meta);
        (
            keep == 1u32,
            (out_cursor + keep_scan.exclusive) as usize,
            ties_taken + eq_scan.total,
            out_cursor + keep_scan.total,
        )
    }

    /// Computes a cube-wide exclusive prefix scan of `value` across all `units_count` units using
    /// `self.scan` (`Planes` or `Shared`), returning each unit's exclusive prefix and the cube
    /// total.
    pub fn scan_units(
        &self,
        value: u32,
        buf_a: &mut Shared<[u32]>,
        buf_b: &mut Shared<[u32]>,
        meta: &mut Shared<[u32]>,
    ) -> UnitScan {
        scan_units_impl(value, buf_a, buf_b, meta, self.units_count, self.scan)
    }
}

#[cube]
fn accumulate_key_bin(
    hist: &Shared<[Atomic<u32>]>,
    key: u32,
    prefix: u32,
    prefix_mask: u32,
    #[comptime] shift: u32,
) {
    if (key & prefix_mask) == prefix {
        let bin = ((key >> shift) & 0xFFu32) as usize;
        hist[bin].fetch_add(1u32);
    }
}

#[cube]
fn resolve_radix_pass(
    hist: &Shared<[Atomic<u32>]>,
    buf_a: &mut Shared<[u32]>,
    buf_b: &mut Shared<[u32]>,
    meta: &mut Shared<[u32]>,
    target_k: u32,
    prefix: u32,
    prefix_mask: u32,
    kept_above: u32,
    valid_count: u32,
    effective_k: u32,
    remaining: u32,
    #[comptime] pass: u32,
    #[comptime] shift: u32,
    #[comptime] units: u32,
    #[comptime] scan: SelectScan,
) -> (u32, u32, u32, u32, u32, u32) {
    let total_in_pass = scan_histogram_descending(hist, buf_a, buf_b, meta, units, scan);
    let (valid_count, effective_k, remaining) = if pass == 0 {
        let eff = select(target_k < total_in_pass, target_k, total_in_pass);
        (total_in_pass, eff, eff)
    } else {
        (valid_count, effective_k, remaining)
    };

    let has_rem = remaining > 0u32;
    if has_rem {
        pick_winning_bin(hist, buf_a, buf_b, meta, remaining, units, scan);
    }
    sync_cube();

    let chosen_bin = select(has_rem, meta[0usize], 0u32);
    let above_in_pass = select(has_rem, meta[1usize], 0u32);
    let next_prefix = select(has_rem, prefix | (chosen_bin << shift), prefix);
    let next_mask = select(has_rem, prefix_mask | (0xFFu32 << shift), prefix_mask);
    sync_cube();

    (
        next_prefix,
        next_mask,
        kept_above + above_in_pass,
        valid_count,
        effective_k,
        remaining - above_in_pass,
    )
}

#[cube]
fn clear_histogram(hist: &Shared<[Atomic<u32>]>, #[comptime] units: u32) {
    for b in range_stepped(UNIT_POS as usize, 256usize, units as usize) {
        hist[b].store(0u32);
    }
}

#[cube]
fn scan_plane_totals(
    buf_b: &mut Shared<[u32]>,
    meta: &mut Shared<[u32]>,
    #[comptime] count: usize,
    #[comptime] total_slot: usize,
) {
    if PLANE_POS == 0u32 {
        let lane = UNIT_POS_PLANE as usize;
        let val = if lane < count { buf_b[lane] } else { 0u32 };
        let excl = plane_exclusive_sum(val);
        if lane < count {
            buf_b[lane] = excl;
        }
        if lane == count - 1usize {
            meta[total_slot] = excl + val;
        }
    }
    sync_cube();
}

#[cube]
fn doubling_scan_step(
    src: &Shared<[u32]>,
    dst: &mut Shared<[u32]>,
    #[comptime] offset: usize,
    #[comptime] len: usize,
    #[comptime] units: u32,
) {
    for i in range_stepped(UNIT_POS as usize, len, units as usize) {
        let prev = if i >= offset { src[i - offset] } else { 0u32 };
        dst[i] = src[i] + prev;
    }
    sync_cube();
}

#[cube]
fn read_shared_scan(buf: &Shared<[u32]>, u: usize, #[comptime] n: usize) -> UnitScan {
    let exclusive = if u > 0usize { buf[u - 1usize] } else { 0u32 };
    UnitScan {
        exclusive,
        total: buf[n - 1usize],
    }
}

/// Computes descending prefix sums over `hist[255..=0]` and returns the total count across all
/// 256 bins (uniform across the cube).
///
/// - Under `SelectScan::Shared`, leaves inclusive descending prefix sums in `buf_a[0..256]`.
/// - Under `SelectScan::Planes`, leaves per-chunk exclusive sums in `buf_a[0..256]` and chunk
///   offsets in `buf_b[0..chunks]`.
#[cube]
fn scan_histogram_descending(
    hist: &Shared<[Atomic<u32>]>,
    buf_a: &mut Shared<[u32]>,
    buf_b: &mut Shared<[u32]>,
    meta: &mut Shared<[u32]>,
    #[comptime] units: u32,
    #[comptime] scan: SelectScan,
) -> u32 {
    match scan {
        SelectScan::Planes { width_count } => {
            let width = comptime!(width_count as usize);
            let chunks = 256usize / width;
            let num_planes = comptime!(units as usize / width);
            let iters = chunks / num_planes;

            #[unroll]
            for iter in 0..iters {
                let chunk = PLANE_POS as usize + iter * num_planes;
                let r = chunk * width + UNIT_POS_PLANE as usize;
                let v = hist[255usize - r].load();
                let excl = plane_exclusive_sum(v);
                buf_a[r] = excl;
                if UNIT_POS_PLANE as usize == width - 1usize {
                    buf_b[chunk] = excl + v;
                }
            }
            sync_cube();
            scan_plane_totals(buf_b, meta, chunks, 2usize);
            meta[2usize]
        }
        SelectScan::Shared => {
            for r in range_stepped(UNIT_POS as usize, 256usize, units as usize) {
                buf_a[r] = hist[255usize - r].load();
            }
            sync_cube();

            #[unroll]
            for step in 0..8usize {
                let offset = 1usize << step;
                if step % 2 == 0 {
                    doubling_scan_step(&*buf_a, buf_b, offset, 256usize, units);
                } else {
                    doubling_scan_step(&*buf_b, buf_a, offset, 256usize, units);
                }
            }
            buf_a[255usize]
        }
    }
}

#[cube]
fn pick_winning_bin(
    hist: &Shared<[Atomic<u32>]>,
    buf_a: &mut Shared<[u32]>,
    buf_b: &mut Shared<[u32]>,
    meta: &mut Shared<[u32]>,
    remaining: u32,
    #[comptime] units: u32,
    #[comptime] scan: SelectScan,
) {
    for r in range_stepped(UNIT_POS as usize, 256usize, units as usize) {
        let (excl, incl) = match scan {
            SelectScan::Planes { width_count } => {
                let excl = buf_a[r] + buf_b[r / comptime!(width_count as usize)];
                (excl, excl + hist[255usize - r].load())
            }
            SelectScan::Shared => {
                let excl = if r > 0usize { buf_a[r - 1usize] } else { 0u32 };
                (excl, buf_a[r])
            }
        };
        if excl < remaining && remaining <= incl {
            meta[0usize] = (255usize - r) as u32;
            meta[1usize] = excl;
        }
    }
}

#[cube]
fn scan_units_impl(
    value: u32,
    buf_a: &mut Shared<[u32]>,
    buf_b: &mut Shared<[u32]>,
    meta: &mut Shared<[u32]>,
    #[comptime] units: u32,
    #[comptime] scan: SelectScan,
) -> UnitScan {
    match scan {
        SelectScan::Planes { width_count } => {
            let width = comptime!(width_count as usize);
            let num_planes = comptime!(units as usize / width);
            let excl_in_plane = plane_exclusive_sum(value);
            if UNIT_POS_PLANE as usize == width - 1usize {
                buf_b[PLANE_POS as usize] = excl_in_plane + value;
            }
            sync_cube();
            scan_plane_totals(buf_b, meta, num_planes, 3usize);
            let exclusive = excl_in_plane + buf_b[PLANE_POS as usize];
            let total = meta[3usize];
            sync_cube();
            UnitScan { exclusive, total }
        }
        SelectScan::Shared => {
            let u = UNIT_POS as usize;
            let n = comptime!(units as usize);
            let steps = comptime!(units.trailing_zeros() as usize);
            buf_a[u] = value;
            sync_cube();

            #[unroll]
            for s in 0..steps {
                let offset = 1usize << s;
                if s % 2 == 0 {
                    doubling_scan_step(&*buf_a, buf_b, offset, n, units);
                } else {
                    doubling_scan_step(&*buf_b, buf_a, offset, n, units);
                }
            }

            let result = if steps % 2 == 0 {
                read_shared_scan(&*buf_a, u, n)
            } else {
                read_shared_scan(&*buf_b, u, n)
            };
            sync_cube();
            result
        }
    }
}
