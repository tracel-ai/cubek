use cubecl::tile::Tile;
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};
use cubek_std::algebra::NanOrder;

use crate::radix_top_k::{OrderKey, SelectScan, Threshold};

/// Selection outcome produced by [`RadixSelector`], pairing the threshold key and tie budget with
/// the observed valid element count and effective `k`.
#[derive(CubeType, Clone, Copy, Debug)]
pub(crate) struct SelectOutcome {
    /// Threshold key and tie budget for `effective_k` elements (all zero when `effective_k == 0`).
    pub threshold: Threshold,
    /// Total valid in-bounds elements counted on pass 0.
    pub valid_count: u32,
    /// Effective selection count `min(target_k, valid_count)`.
    pub effective_k: u32,
}

/// Exclusive prefix-scan result for one unit across a cube-wide chunk of `units` elements.
#[derive(CubeType, Clone, Copy, Debug)]
pub(crate) struct UnitScan {
    /// Sum of values from units `0..UNIT_POS`.
    pub exclusive: u32,
    /// Total sum across all units `0..units`.
    pub total: u32,
}

/// Crate-private Behavior Struct performing 256-bin MSB-first radix selection and cube-wide
/// exclusive prefix scans over shared memory.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct RadixSelector {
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
    pub(crate) const fn new(units_count: u32, scan: SelectScan, nan_order: NanOrder) -> Self {
        Self {
            units_count,
            scan,
            nan_order,
        }
    }

    /// Bytes of shared memory required by the histogram, scan buffers, and broadcast metadata.
    pub(crate) const fn shared_memory_bytes(&self) -> usize {
        // `hist` (256 u32) + `buf_a` (256 u32) + `buf_b` (256 u32 for Shared, or 16 u32 for
        // Planes) + `meta` (4 u32).
        let aux_words = match self.scan {
            SelectScan::Planes { .. } => 16usize,
            SelectScan::Shared => 256usize,
        };
        (256 + 256 + aux_words + 4) * size_of::<u32>()
    }
}

#[cube]
impl RadixSelector {
    /// Selects the `k`-th largest threshold over all in-bounds elements of `input` (a flat 1-D row
    /// or slice window), returning both the threshold and the observed valid element count.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn select_tile<In: Numeric>(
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
            let shift = comptime!(24u32 - pass * 8u32);
            clear_histogram(hist, self.units_count);
            sync_cube();

            let mut idx = UNIT_POS as usize;
            while idx < window_len {
                if view.is_in_bounds(idx) {
                    let val = view.read_unchecked(idx).extract(0usize);
                    let key = key_codec.runtime().encode::<In>(val);
                    if (key & prefix_mask) == prefix {
                        let bin = ((key >> shift) & 0xFFu32) as usize;
                        hist[bin].fetch_add(1u32);
                    }
                }
                idx += self.units_count as usize;
            }
            sync_cube();

            let total_in_pass =
                scan_histogram_descending(hist, buf_a, buf_b, meta, self.units_count, self.scan);

            if comptime!(pass == 0) {
                valid_count = total_in_pass;
                effective_k = select(target_k < total_in_pass, target_k, total_in_pass);
                remaining = effective_k;
            }

            if remaining > 0u32 {
                pick_winning_bin(
                    hist,
                    buf_a,
                    buf_b,
                    meta,
                    remaining,
                    self.units_count,
                    self.scan,
                );
            }
            sync_cube();

            if remaining > 0u32 {
                let chosen_bin = meta[0usize];
                let above_in_pass = meta[1usize];
                prefix |= chosen_bin << shift;
                prefix_mask |= 0xFFu32 << shift;
                kept_above += above_in_pass;
                remaining -= above_in_pass;
            }
            sync_cube();
        }

        SelectOutcome {
            threshold: Threshold {
                key: prefix,
                kept: kept_above,
                ties: remaining,
            },
            valid_count,
            effective_k,
        }
    }

    /// Selects the `k`-th largest threshold over a multi-slice partial pool laid out as
    /// `part_count` slices of `slot_cap` entries (`partials[p * slot_cap + s]`, valid iff
    /// `partial_indices[p * slot_cap + s] != u32::MAX`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn select_pool<In: Numeric>(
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
            let shift = comptime!(24u32 - pass * 8u32);
            clear_histogram(hist, self.units_count);
            sync_cube();

            let mut flat_idx = UNIT_POS as usize;
            while flat_idx < pool_len {
                let p = flat_idx / per_part_slots;
                let s = flat_idx - p * per_part_slots;
                let tile_pos = p * slot_cap + s;
                let orig = idx_view.read(tile_pos).extract(0usize);
                if orig != u32::MAX {
                    let val = val_view.read(tile_pos).extract(0usize);
                    let key = key_codec.runtime().encode::<In>(val);
                    if (key & prefix_mask) == prefix {
                        let bin = ((key >> shift) & 0xFFu32) as usize;
                        hist[bin].fetch_add(1u32);
                    }
                }
                flat_idx += self.units_count as usize;
            }
            sync_cube();

            let total_in_pass =
                scan_histogram_descending(hist, buf_a, buf_b, meta, self.units_count, self.scan);

            if comptime!(pass == 0) {
                valid_count = total_in_pass;
                effective_k = select(target_k < total_in_pass, target_k, total_in_pass);
                remaining = effective_k;
            }

            if remaining > 0u32 {
                pick_winning_bin(
                    hist,
                    buf_a,
                    buf_b,
                    meta,
                    remaining,
                    self.units_count,
                    self.scan,
                );
            }
            sync_cube();

            if remaining > 0u32 {
                let chosen_bin = meta[0usize];
                let above_in_pass = meta[1usize];
                prefix |= chosen_bin << shift;
                prefix_mask |= 0xFFu32 << shift;
                kept_above += above_in_pass;
                remaining -= above_in_pass;
            }
            sync_cube();
        }

        SelectOutcome {
            threshold: Threshold {
                key: prefix,
                kept: kept_above,
                ties: remaining,
            },
            valid_count,
            effective_k,
        }
    }

    /// Computes a cube-wide exclusive prefix scan of `value` across all `units_count` units using
    /// `self.scan` (`Planes` or `Shared`), returning each unit's exclusive prefix and the cube
    /// total.
    pub(crate) fn scan_units(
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
fn clear_histogram(hist: &Shared<[Atomic<u32>]>, #[comptime] units: u32) {
    let mut b = UNIT_POS as usize;
    while b < 256usize {
        hist[b].store(0u32);
        b += units as usize;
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
    match comptime!(scan) {
        SelectScan::Planes { width_count } => {
            let width = comptime!(width_count as usize);
            let chunks = comptime!(256usize / width);
            let num_planes = comptime!(units as usize / width);
            let iters = comptime!(chunks / num_planes);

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

            if PLANE_POS == 0u32 {
                let lane = UNIT_POS_PLANE as usize;
                let ct = if lane < chunks { buf_b[lane] } else { 0u32 };
                let ct_excl = plane_exclusive_sum(ct);
                if lane < chunks {
                    buf_b[lane] = ct_excl;
                }
                if lane == chunks - 1usize {
                    meta[2usize] = ct_excl + ct;
                }
            }
            sync_cube();
            meta[2usize]
        }
        SelectScan::Shared => {
            let mut r = UNIT_POS as usize;
            while r < 256usize {
                buf_a[r] = hist[255usize - r].load();
                r += units as usize;
            }
            sync_cube();

            #[unroll]
            for step in 0..8usize {
                let offset = comptime!(1usize << step);
                let mut i = UNIT_POS as usize;
                if comptime!(step % 2 == 0) {
                    while i < 256usize {
                        let cur = buf_a[i];
                        let prev = if i >= offset { buf_a[i - offset] } else { 0u32 };
                        buf_b[i] = cur + prev;
                        i += units as usize;
                    }
                } else {
                    while i < 256usize {
                        let cur = buf_b[i];
                        let prev = if i >= offset { buf_b[i - offset] } else { 0u32 };
                        buf_a[i] = cur + prev;
                        i += units as usize;
                    }
                }
                sync_cube();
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
    match comptime!(scan) {
        SelectScan::Planes { width_count } => {
            let width = comptime!(width_count as usize);
            let mut r = UNIT_POS as usize;
            while r < 256usize {
                let chunk = r / width;
                let excl = buf_a[r] + buf_b[chunk];
                let count = hist[255usize - r].load();
                let incl = excl + count;
                if excl < remaining && remaining <= incl {
                    meta[0usize] = (255usize - r) as u32;
                    meta[1usize] = excl;
                }
                r += units as usize;
            }
        }
        SelectScan::Shared => {
            let mut r = UNIT_POS as usize;
            while r < 256usize {
                let excl = if r > 0usize { buf_a[r - 1usize] } else { 0u32 };
                let incl = buf_a[r];
                if excl < remaining && remaining <= incl {
                    meta[0usize] = (255usize - r) as u32;
                    meta[1usize] = excl;
                }
                r += units as usize;
            }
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
    match comptime!(scan) {
        SelectScan::Planes { width_count } => {
            let width = comptime!(width_count as usize);
            let num_planes = comptime!(units as usize / width);
            let excl_in_plane = plane_exclusive_sum(value);
            if UNIT_POS_PLANE as usize == width - 1usize {
                buf_b[PLANE_POS as usize] = excl_in_plane + value;
            }
            sync_cube();

            if PLANE_POS == 0u32 {
                let lane = UNIT_POS_PLANE as usize;
                let pt = if lane < num_planes { buf_b[lane] } else { 0u32 };
                let pt_excl = plane_exclusive_sum(pt);
                if lane < num_planes {
                    buf_b[lane] = pt_excl;
                }
                if lane == num_planes - 1usize {
                    meta[3usize] = pt_excl + pt;
                }
            }
            sync_cube();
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
                let offset = comptime!(1usize << s);
                if comptime!(s % 2 == 0) {
                    let cur = buf_a[u];
                    let prev = if u >= offset { buf_a[u - offset] } else { 0u32 };
                    buf_b[u] = cur + prev;
                } else {
                    let cur = buf_b[u];
                    let prev = if u >= offset { buf_b[u - offset] } else { 0u32 };
                    buf_a[u] = cur + prev;
                }
                sync_cube();
            }

            let exclusive = if comptime!(steps % 2 == 0) {
                if u > 0usize { buf_a[u - 1usize] } else { 0u32 }
            } else if u > 0usize {
                buf_b[u - 1usize]
            } else {
                0u32
            };
            let total = if comptime!(steps % 2 == 0) {
                buf_a[n - 1usize]
            } else {
                buf_b[n - 1usize]
            };
            sync_cube();
            UnitScan { exclusive, total }
        }
    }
}
