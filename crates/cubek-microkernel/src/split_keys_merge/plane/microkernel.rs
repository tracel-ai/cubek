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
///
/// # Guarantees
///
/// - Reads only slots `0..active_splits` and writes the normalized merged output (and `logsumexp`
///   when present) for `0..slot_box.seq_q.min(queries)`.
#[cube]
pub fn plane_split_keys_merge_microkernel<EA: Float, E: Float, N: Size>(
    // Read only, taken as the kernel holds them: cube code passes no `&mut` where a `&` is asked.
    slot_out: &mut Tensor<Vector<EA, N>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    out: &mut Tensor<E>,
    logsumexp: ComptimeOption<&mut Tensor<EA>>,
    slot_box: &SlotBox,
    active_splits: usize,
    #[comptime] slots: SlotShape,
    #[comptime] queries: usize,
) {
    plane_split_keys_merge_strided_microkernel::<EA, E, N>(
        slot_out,
        slot_max,
        slot_sum,
        out,
        logsumexp,
        slot_box,
        active_splits,
        0usize,
        1usize,
        slots,
        queries,
    );
}

/// [`plane_split_keys_merge_microkernel`], each plane of a `plane_count`-plane cube merging every
/// `plane_count`-th query starting at `plane_index`, so a multi-plane last-arriving cube merges
/// its box's queries in parallel across planes instead of serially on plane 0.
#[cube]
#[allow(clippy::too_many_arguments)]
pub fn plane_split_keys_merge_strided_microkernel<EA: Float, E: Float, N: Size>(
    // Read only, taken as the kernel holds them: cube code passes no `&mut` where a `&` is asked.
    slot_out: &mut Tensor<Vector<EA, N>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    out: &mut Tensor<E>,
    mut logsumexp: ComptimeOption<&mut Tensor<EA>>,
    slot_box: &SlotBox,
    active_splits: usize,
    plane_index: usize,
    plane_count: usize,
    #[comptime] slots: SlotShape,
    #[comptime] queries: usize,
) {
    let SlotShape { units, val_dim, .. } = slots;
    let width = slot_out.vector_size();
    let lines = comptime!(val_dim / width);
    let elements = lines.div_ceil(units);

    let lane = UNIT_POS_PLANE as usize;

    #[unroll]
    for r in 0..queries {
        if r % plane_count == plane_index && r < slot_box.seq_q {
            let mut row = MergedSlotRow::<EA, N>::new(
                slot_out,
                slot_max,
                slot_sum,
                slot_box.first_row + r,
                active_splits,
                slots,
            );

            #[comptime]
            match logsumexp {
                ComptimeOption::Some(ref mut logsumexp) => {
                    if lane == 0 {
                        let at = slot_box.batch * logsumexp.stride(0)
                            + slot_box.kv * logsumexp.stride(1)
                            + slot_box.head * logsumexp.stride(2)
                            + (slot_box.first_query + r) * logsumexp.stride(3);
                        logsumexp[at] = row.logsumexp();
                    }
                }
                ComptimeOption::None => {}
            }

            let merged = row.normalized();

            let row_start = slot_box.batch * out.stride(0)
                + slot_box.kv * out.stride(1)
                + slot_box.head * out.stride(2)
                + (slot_box.first_query + r) * out.stride(3);
            let element_stride = out.stride(4);

            #[unroll]
            for e in 0..elements {
                let line = lane + e * units;
                if line < lines {
                    #[unroll]
                    for j in 0..width {
                        out[row_start + (line * width + j) * element_stride] =
                            E::cast_from(merged[e].extract(j));
                    }
                }
            }
        }
    }
}

/// One plane's share of the rows a group of planes split the keys of, merged from the slots
/// they left (`MergedSlotRow::new`) and written into `out`, normalized: of the group's first
/// `queries` rows, which lie from row `first_row` of the slots as `slots` states, the plane
/// merges each `r` whose remainder by the planes splitting the keys is `split`, its place among
/// them. `out`, and `logsumexp` where the caller asks for each row's, are windowed to the group's
/// rows. A row whose every slot saw nothing writes zeros, and the minimum value as its logsumexp.
#[cube]
pub(crate) fn plane_merge_rows_microkernel<EA: Float, E: Float, N: Size>(
    // Read only, taken as the cube holds them: cube code passes no `&mut` where a `&` is asked.
    slot_out: &mut [Vector<EA, N>],
    slot_max: &mut [EA],
    slot_sum: &mut [EA],
    out: &Tile,
    logsumexp: &ComptimeOption<Tile>,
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
/// `out`, and `logsumexp` where the caller asks for each row's, are windowed to the plane's rows.
/// A row whose every slot saw nothing writes zeros, and the minimum value as its logsumexp.
#[cube]
pub(crate) fn plane_merge_slot_rows_microkernel<EA: Float, E: Float, N: Size>(
    // Read only, taken as the kernel holds them: cube code passes no `&mut` where a `&` is asked.
    slot_out: &mut [Vector<EA, N>],
    slot_max: &mut [EA],
    slot_sum: &mut [EA],
    out: &Tile,
    logsumexp: &ComptimeOption<Tile>,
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
