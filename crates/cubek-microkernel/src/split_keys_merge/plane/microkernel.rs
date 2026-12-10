use crate::attention::fold_sink;
use crate::split_keys_merge::{SlotBox, SlotShape};
use cubecl::tile::space::UnitShare;
use cubecl::tile::{Monoid, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// The slots of `slot_box`'s queries, laid out as `slots` states, merged into those queries of
/// `out` by one plane, a query at a time (`MergedSlotRow::new`), the first `queries` of the box,
/// and each query's logsumexp written where the caller asks for it. A query whose every slot saw
/// nothing stays zero, its logsumexp the minimum value.
///
/// The slots lie as [`SlotBox`] states; `out` is the attention's output,
/// `[b, kv, g, q, dv]` at its own strides, and `logsumexp` `[b, kv, g, q]` at its own.
///
/// # Assumptions
///
/// - `active_splits <= slots.splits` and every slot in `0..active_splits` of `slot_box` has been
///   written before this microkernel runs.
/// - Called by one full plane of `slots.units` units (`UNIT_POS_PLANE < slots.units`).
/// - `sinks`, when present, is laid out `[b, kv, g, q]` like `logsumexp`.
///
/// # Guarantees
///
/// - Reads only slots `0..active_splits` and writes the normalized merged output (and `logsumexp`
///   when present) for `0..slot_box.seq_q.min(queries)`.
/// - Where there are `sinks`, one logit a query with no value, each query's logit is taken in
///   once, and a query that saw nothing writes zero with its logit as its logsumexp.
#[cube]
pub fn plane_split_keys_merge_microkernel<EA: Float, E: Float, N: Size>(
    // Read only, taken as the kernel holds them: cube code passes no `&mut` where a `&` is asked.
    slot_out: &mut Tensor<Vector<EA, N>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    out: &mut Tensor<E>,
    logsumexp: ComptimeOption<&mut Tensor<EA>>,
    sinks: &ComptimeOption<&Tensor<EA>>,
    slot_box: &SlotBox,
    active_splits: usize,
    #[comptime] slots: SlotShape,
    #[comptime] queries: usize,
) {
    let plane_index = 0usize;
    let plane_count = 1usize;
    plane_strided_split_keys_merge_microkernel::<EA, E, N>(
        slot_out,
        slot_max,
        slot_sum,
        out,
        logsumexp,
        sinks,
        slot_box,
        active_splits,
        plane_index,
        plane_count,
        slots,
        queries,
    );
}

/// [`plane_split_keys_merge_microkernel`], each plane of a `plane_count`-plane cube merging every
/// `plane_count`-th query starting at `plane_index` in parallel across planes.
///
/// # Assumptions
///
/// - `active_splits <= slots.splits` and every slot in `0..active_splits` of `slot_box` has been
///   written before this microkernel runs.
/// - `plane_count >= 1`, `plane_index < plane_count`, and both are uniform across every unit of
///   the plane.
/// - Called by full hardware planes of `slots.units` units (`UNIT_POS_PLANE < slots.units`), with
///   every plane in `0..plane_count.min(queries)` participating.
///
/// # Guarantees
///
/// - Merges each row `r` in `0..slot_box.seq_q.min(queries)` with `r % plane_count == plane_index`
///   and writes its normalized output (and `logsumexp` when present).
#[cube]
pub(crate) fn plane_strided_split_keys_merge_microkernel<EA: Float, E: Float, N: Size>(
    // Read only, taken as the kernel holds them: cube code passes no `&mut` where a `&` is asked.
    slot_out: &mut Tensor<Vector<EA, N>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    out: &mut Tensor<E>,
    logsumexp: ComptimeOption<&mut Tensor<EA>>,
    sinks: &ComptimeOption<&Tensor<EA>>,
    slot_box: &SlotBox,
    active_splits: usize,
    plane_index: usize,
    plane_count: usize,
    #[comptime] slots: SlotShape,
    #[comptime] queries: usize,
) {
    let limit = slot_box.seq_q.min(queries);
    #[comptime]
    match logsumexp {
        ComptimeOption::Some(logsumexp) => merge_strided_rows_with_logsumexp::<EA, E, N>(
            slot_out,
            slot_max,
            slot_sum,
            out,
            logsumexp,
            sinks,
            slot_box,
            active_splits,
            plane_index,
            plane_count,
            limit,
            slots,
        ),
        ComptimeOption::None => merge_strided_rows::<EA, E, N>(
            slot_out,
            slot_max,
            slot_sum,
            out,
            sinks,
            slot_box,
            active_splits,
            plane_index,
            plane_count,
            limit,
            slots,
        ),
    }
}

/// Merge this plane's strided rows in `0..limit` into `out` and `logsumexp`.
#[cube]
fn merge_strided_rows_with_logsumexp<EA: Float, E: Float, N: Size>(
    slot_out: &mut Tensor<Vector<EA, N>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    out: &mut Tensor<E>,
    logsumexp: &mut Tensor<EA>,
    sinks: &ComptimeOption<&Tensor<EA>>,
    slot_box: &SlotBox,
    active_splits: usize,
    plane_index: usize,
    plane_count: usize,
    limit: usize,
    #[comptime] slots: SlotShape,
) {
    let mut r = plane_index;
    while r < limit {
        let lse = merge_query_row::<EA, E, N>(
            slot_out,
            slot_max,
            slot_sum,
            out,
            sinks,
            slot_box,
            active_splits,
            r,
            slots,
        );
        store_lane0_logsumexp::<EA>(logsumexp, slot_box, r, lse);
        r += plane_count;
    }
}

/// Merge this plane's strided rows in `0..limit` into `out` without writing `logsumexp`.
#[cube]
fn merge_strided_rows<EA: Float, E: Float, N: Size>(
    slot_out: &mut Tensor<Vector<EA, N>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    out: &mut Tensor<E>,
    sinks: &ComptimeOption<&Tensor<EA>>,
    slot_box: &SlotBox,
    active_splits: usize,
    plane_index: usize,
    plane_count: usize,
    limit: usize,
    #[comptime] slots: SlotShape,
) {
    let mut r = plane_index;
    while r < limit {
        let _ = merge_query_row::<EA, E, N>(
            slot_out,
            slot_max,
            slot_sum,
            out,
            sinks,
            slot_box,
            active_splits,
            r,
            slots,
        );
        r += plane_count;
    }
}

/// Merge a single query row `r` of `slot_box` across `0..active_splits`, take in its logit where
/// there are `sinks`, write its normalized output into `out`, and return its logsumexp.
#[allow(
    clippy::clone_on_copy,
    reason = "the cube macro expands no dereference of a comptime option, only its clone"
)]
#[cube]
fn merge_query_row<EA: Float, E: Float, N: Size>(
    slot_out: &mut Tensor<Vector<EA, N>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    out: &mut Tensor<E>,
    sinks: &ComptimeOption<&Tensor<EA>>,
    slot_box: &SlotBox,
    active_splits: usize,
    r: usize,
    #[comptime] slots: SlotShape,
) -> EA {
    let mut row = MergedSlotRow::<EA, N>::new(
        slot_out,
        slot_max,
        slot_sum,
        slot_box.first_row + r,
        active_splits,
        slots,
    );

    #[comptime]
    match sinks.clone() {
        ComptimeOption::Some(sinks) => row.fold_sink(sink_of_row::<EA>(sinks, slot_box, r)),
        ComptimeOption::None => {}
    }

    let lse = row.logsumexp();
    let merged = row.normalized();
    write_merged_row::<EA, E, N>(out, slot_box, r, &merged, slot_out.vector_size(), slots);
    lse
}

/// Element offset of `(slot_box.batch, slot_box.kv, slot_box.head, slot_box.first_query + r)` in
/// a 4D+ tensor laid out with those leading axes.
#[cube]
fn slot_row_offset<T: CubePrimitive>(
    tensor: &mut Tensor<T>,
    slot_box: &SlotBox,
    r: usize,
) -> usize {
    slot_box.batch * tensor.stride(0)
        + slot_box.kv * tensor.stride(1)
        + slot_box.head * tensor.stride(2)
        + (slot_box.first_query + r) * tensor.stride(3)
}

/// The logit of row `r` of `slot_box` in `sinks`, laid out as the logsumexp is. Apart
/// from `slot_row_offset`, which takes its tensor by `&mut` where `sinks` is only read.
#[cube]
fn sink_of_row<EA: Float>(sinks: &Tensor<EA>, slot_box: &SlotBox, r: usize) -> EA {
    sinks[slot_box.batch * sinks.stride(0)
        + slot_box.kv * sinks.stride(1)
        + slot_box.head * sinks.stride(2)
        + (slot_box.first_query + r) * sinks.stride(3)]
}

/// Store `value` at row `r` of `logsumexp` from lane 0.
#[cube]
fn store_lane0_logsumexp<EA: Float>(
    logsumexp: &mut Tensor<EA>,
    slot_box: &SlotBox,
    r: usize,
    value: EA,
) {
    let at = slot_row_offset(logsumexp, slot_box, r);
    if UNIT_POS_PLANE == 0 {
        logsumexp[at] = value;
    }
}

/// Write a plane's normalized output lines for row `r` of `slot_box` into `out`.
#[cube]
fn write_merged_row<EA: Float, E: Float, N: Size>(
    out: &mut Tensor<E>,
    slot_box: &SlotBox,
    r: usize,
    merged: &Array<Vector<EA, N>>,
    #[comptime] width: usize,
    #[comptime] slots: SlotShape,
) {
    let SlotShape { units, val_dim, .. } = slots;
    let lines = val_dim / width;
    let elements = lines.div_ceil(units);
    let lane = UNIT_POS_PLANE as usize;

    let row_start = slot_row_offset(out, slot_box, r);
    let element_stride = out.stride(4);

    #[unroll]
    for e in 0..elements {
        let line = lane + e * units;
        if line < lines {
            store_merged_line::<EA, E, N>(out, row_start, element_stride, line, merged[e], width);
        }
    }
}

/// Store one vector `values` at `line` of `out` starting at `row_start`.
#[cube]
fn store_merged_line<EA: Float, E: Float, N: Size>(
    out: &mut Tensor<E>,
    row_start: usize,
    element_stride: usize,
    line: usize,
    values: Vector<EA, N>,
    #[comptime] width: usize,
) {
    #[unroll]
    for j in 0..width {
        out[row_start + (line * width + j) * element_stride] = E::cast_from(values.extract(j));
    }
}

/// One plane's share of the rows a group of planes split the keys of, merged from the slots
/// they left (`MergedSlotRow::new`) and written into `out`, normalized: of the group's first
/// `queries` rows, which lie from row `first_row` of the slots as `slots` states, the plane
/// merges each `r` whose remainder by the planes splitting the keys is `split`, its place among
/// them. `out`, and `logsumexp` where the caller asks for each row's, are windowed to the group's
/// rows, and so are `sinks`, one logit a row with no value that each merged row takes in once
/// before it is normalized, and the logsumexp counts. A row whose every slot saw nothing writes
/// zeros, and the minimum value as its logsumexp, or its logit where there are `sinks`.
#[cube]
pub(crate) fn plane_merge_rows_microkernel<EA: Float, E: Float, N: Size>(
    // Read only, taken as the cube holds them: cube code passes no `&mut` where a `&` is asked.
    slot_out: &mut [Vector<EA, N>],
    slot_max: &mut [EA],
    slot_sum: &mut [EA],
    out: &Tile,
    logsumexp: &ComptimeOption<Tile>,
    sinks: &ComptimeOption<Tile>,
    first_row: usize,
    split: usize,
    #[comptime] slots: SlotShape,
    #[comptime] queries: usize,
) {
    let SlotShape {
        units,
        val_dim,
        splits,
    } = slots;
    let width = N::value();
    let lines_of_value = comptime!(val_dim / width);

    let lane = UNIT_POS_PLANE as usize;

    let mut out = out.clone();
    let mut lines = out.flat_mut::<E, N>();

    #[unroll]
    for r in 0..queries {
        if r % splits == split {
            let mut row = MergedSlotRow::<EA, N>::new(
                slot_out,
                slot_max,
                slot_sum,
                first_row + r,
                splits,
                slots,
            );

            row.fold_sink_of(sinks, r);

            #[comptime]
            match logsumexp {
                ComptimeOption::Some(logsumexp) => {
                    if lane == 0 {
                        let mut logsumexp = logsumexp.clone();
                        logsumexp
                            .flat_mut::<EA, Const<1>>()
                            .write(r, Vector::cast_from(row.logsumexp()));
                    }
                }
                ComptimeOption::None => {}
            }

            let merged = row.normalized();

            #[unroll]
            for e in 0..lines_of_value.div_ceil(units) {
                let line = lane + e * units;
                if line < lines_of_value {
                    lines.write(r * lines_of_value + line, Vector::cast_from(merged[e]));
                }
            }
        }
    }
}

/// One plane's rows merged from the slots the cubes that shared their keys left and written into
/// `out`, normalized: the first `rows` of the plane's queries, which lie from row `first_row` of
/// the slots as `slots` states, each from its first `holders` slots (`MergedSlotRow::new`).
/// `out`, and `logsumexp` where the caller asks for each row's, are windowed to the plane's rows,
/// and so are `sinks`, one logit a row with no value that each merged row takes in once before it
/// is normalized, and the logsumexp counts. A row whose every slot saw nothing writes zeros, and
/// the minimum value as its logsumexp, or its logit where there are `sinks`.
#[cube]
pub(crate) fn plane_merge_slot_rows_microkernel<EA: Float, E: Float, N: Size>(
    // Read only, taken as the kernel holds them: cube code passes no `&mut` where a `&` is asked.
    slot_out: &mut [Vector<EA, N>],
    slot_max: &mut [EA],
    slot_sum: &mut [EA],
    out: &Tile,
    logsumexp: &ComptimeOption<Tile>,
    sinks: &ComptimeOption<Tile>,
    first_row: usize,
    rows: usize,
    holders: usize,
    #[comptime] slots: SlotShape,
    #[comptime] queries: usize,
) {
    let SlotShape { units, val_dim, .. } = slots;
    let width = N::value();
    let lines_of_value = comptime!(val_dim / width);

    let lane = UNIT_POS_PLANE as usize;

    let mut out = out.clone();
    let mut lines = out.flat_mut::<E, N>();

    #[unroll]
    for r in 0..queries {
        if r < rows {
            let mut row = MergedSlotRow::<EA, N>::new(
                slot_out,
                slot_max,
                slot_sum,
                first_row + r,
                holders,
                slots,
            );

            row.fold_sink_of(sinks, r);

            #[comptime]
            match logsumexp {
                ComptimeOption::Some(logsumexp) => {
                    if lane == 0 {
                        let mut logsumexp = logsumexp.clone();
                        logsumexp
                            .flat_mut::<EA, Const<1>>()
                            .write(r, Vector::cast_from(row.logsumexp()));
                    }
                }
                ComptimeOption::None => {}
            }

            let merged = row.normalized();

            #[unroll]
            for e in 0..lines_of_value.div_ceil(units) {
                let line = lane + e * units;
                if line < lines_of_value {
                    lines.write(r * lines_of_value + line, Vector::cast_from(merged[e]));
                }
            }
        }
    }
}

/// [`plane_merge_rows_microkernel`], its merged rows left undivided in slots rather than written:
/// of the first `rows`, row `r`'s line `l` at slot `first_slot + r · row_stride` times the lines
/// of a value, plus `l`, of `out`, its merged max and sum at that slot of `max` and `sum`. What a
/// merge across cubes reads is one slot a cube, whatever its planes.
#[cube]
pub(crate) fn plane_merge_rows_partial_microkernel<EA: Float, N: Size>(
    // Read only, taken as the cube holds them: cube code passes no `&mut` where a `&` is asked.
    slot_out: &mut [Vector<EA, N>],
    slot_max: &mut [EA],
    slot_sum: &mut [EA],
    out: &mut [Vector<EA, N>],
    max: &mut [EA],
    sum: &mut [EA],
    first_row: usize,
    split: usize,
    first_slot: usize,
    row_stride: usize,
    rows: usize,
    #[comptime] slots: SlotShape,
    #[comptime] queries: usize,
) {
    let SlotShape {
        units,
        val_dim,
        splits,
    } = slots;
    let width = N::value();
    let lines_of_value = comptime!(val_dim / width);

    let lane = UNIT_POS_PLANE as usize;

    #[unroll]
    for r in 0..queries {
        if r % splits == split && r < rows {
            let merged = MergedSlotRow::<EA, N>::new(
                slot_out,
                slot_max,
                slot_sum,
                first_row + r,
                splits,
                slots,
            );

            let slot = first_slot + r * row_stride;
            #[unroll]
            for e in 0..lines_of_value.div_ceil(units) {
                let line = lane + e * units;
                if line < lines_of_value {
                    out[slot * lines_of_value + line] = merged.lines[e];
                }
            }

            if lane == 0 {
                max[slot] = merged.max;
                sum[slot] = merged.sum;
            }
        }
    }
}

/// One row's slots merged into one partial, as a plane holds it: each unit's lines of the row's
/// unnormalized output, line `e` the row's line `lane + e · units`, and the row's merged max and
/// sum, the same on every unit. Itself a partial of the row where the slots held only some of its
/// keys, and the row's output once [`normalized`](Self::normalized).
#[derive(CubeType)]
struct MergedSlotRow<EA: Float, N: Size> {
    lines: Array<Vector<EA, N>>,
    max: EA,
    sum: EA,
}

#[cube]
impl<EA: Float, N: Size> MergedSlotRow<EA, N> {
    /// Row `row`'s slots merged by one plane, sharing the row's work: every unit reads every
    /// `units`-th slot's max to find the row's merged max and weighs its slots by `exp(max − merged
    /// max)`, the plane sums the weighed running sums, and each unit adds slots' outputs into its
    /// lines of the row, weighed by the weight the unit holding that slot hands round. Every weight
    /// is handed round before any output is read, so the reads of a row's slots are in flight
    /// together. A row whose every slot saw nothing merges to a sum of zero.
    ///
    /// A row of fewer lines than the plane has units would leave the units past them idle while the
    /// rest read every slot: where its lines are a power of two, the plane's units form groups of
    /// that many, each group reading every `groups`-th slot, and the groups' sums meet once every
    /// slot is read. A unit past the row's lines then holds its group's copy of line `lane %
    /// lines`.
    ///
    /// The slots lie in any memory, laid out as [`SlotShape`] states: device memory where
    /// cubes meet, shared memory where a cube's planes do. Only the first `holders` of a row's
    /// slots hold parts of it, as many as cubes shared its keys; the rest are not read.
    fn new(
        // Read only, taken as the kernel holds them: cube code passes no `&mut` where a `&` is
        // asked.
        slot_out: &mut [Vector<EA, N>],
        slot_max: &mut [EA],
        slot_sum: &mut [EA],
        row: usize,
        holders: usize,
        #[comptime] shape: SlotShape,
    ) -> MergedSlotRow<EA, N> {
        let SlotShape {
            units,
            val_dim,
            splits,
        } = shape;
        let width = slot_out.vector_size();
        let lines = comptime!(val_dim / width);
        let groups = comptime!(if lines < units && lines.is_power_of_two() {
            units / lines
        } else {
            1
        });

        let elements = lines.div_ceil(units);
        let rounds = splits.div_ceil(units);
        let per_group = units.min(splits).div_ceil(groups);

        let lane = UNIT_POS_PLANE as usize;
        let (group, line_lane) = match groups {
            1 => (0usize, lane),
            _ => (lane / lines, lane % lines),
        };

        let first_slot = row * splits;

        // The row's merged max, each unit reading every `units`-th slot's.
        let mut own_max = EA::min_value();
        #[unroll]
        for round in 0..rounds {
            let own = round * units + lane;
            if own < holders {
                own_max = max(own_max, slot_max[first_slot + own]);
            }
        }

        let merged = plane_max(own_max);

        // Each slot weighed to the merged max: its sum into the row's, its output into the lines.
        let mut sums = Array::<Vector<EA, N>>::new(elements);
        #[unroll]
        for e in 0..elements {
            sums[e] = Vector::cast_from(0u32);
        }

        let log2_e = EA::new(core::f64::consts::LOG2_E);
        let mut total = EA::from_int(0);
        #[unroll]
        for round in 0..rounds {
            let own = round * units + lane;
            let mut weight = EA::from_int(0);
            if own < holders {
                weight = ((slot_max[first_slot + own] - merged) * log2_e).exp2();
                total += weight * slot_sum[first_slot + own];
            }

            // The weight of the `k`-th slot this unit's group reads in the round, from the unit
            // holding it.
            let mut handed = Array::<EA>::new(per_group);
            #[unroll]
            for k in 0..per_group {
                handed[k] = match groups {
                    1 => plane_broadcast(weight, k as u32),
                    _ => plane_shuffle(weight, (k * groups + group) as u32),
                };
            }

            #[unroll]
            for k in 0..per_group {
                let index = round * units + k * groups + group;
                if index < holders {
                    let slot = first_slot + index;
                    #[unroll]
                    for e in 0..elements {
                        let line = line_lane + e * units;
                        if line < lines {
                            sums[e] += Vector::cast_from(handed[k]) * slot_out[slot * lines + line];
                        }
                    }
                }
            }
        }

        if groups > 1 {
            let across_groups = comptime!(UnitShare::Group {
                unit_bits: (units - 1) & !(lines - 1)
            });

            sums[0] = across_groups.reduce::<Vector<EA, N>>(sums[0], Monoid::Sum);
        }

        MergedSlotRow::<EA, N> {
            lines: sums,
            max: merged,
            sum: plane_sum(total),
        }
    }

    /// The row moved on past one more logit with no value, `sink` in natural units: the max rises
    /// to it where it is higher, the sum and the lines shrink by `exp(max before − max after)`,
    /// and the sum gains `exp(sink − max after)`. A row that saw no key gets a sum of one and
    /// lines of zero.
    ///
    /// Only a merge that ends its rows calls it: a partial merge is itself merged again.
    fn fold_sink(&mut self, sink: EA) {
        let folded = fold_sink::<EA>(self.max, self.sum, sink);
        self.sum = folded.total;
        self.max = folded.max;

        #[unroll]
        for e in 0..self.lines.len() {
            self.lines[e] *= Vector::cast_from(folded.factor);
        }
    }

    /// The logit of the window's row `r` in `sinks`, where there are any, taken in
    /// (`fold_sink`).
    fn fold_sink_of(&mut self, sinks: &ComptimeOption<Tile>, r: usize) {
        #[comptime]
        match sinks {
            ComptimeOption::Some(sinks) => {
                self.fold_sink(sinks.flat::<EA, Const<1>>().read(r).extract(0usize));
            }
            ComptimeOption::None => {}
        }
    }

    /// The row's logsumexp, `max + ln(sum)`: the minimum value where no slot saw a key.
    fn logsumexp(&self) -> EA {
        select(
            self.sum > EA::from_int(0),
            self.max + self.sum.ln(),
            EA::min_value(),
        )
    }

    /// The unit's lines divided by the row's sum: the row's output, zero where no slot saw a key.
    fn normalized(&mut self) -> Array<Vector<EA, N>> {
        let recip = select(
            self.sum > EA::from_int(0),
            EA::from_int(1) / self.sum,
            EA::from_int(0),
        );

        #[unroll]
        for e in 0..self.lines.len() {
            self.lines[e] *= Vector::cast_from(recip);
        }

        self.lines
    }
}
