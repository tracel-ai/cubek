//! What every carrier does with one line: read it and index its lanes.

use crate::reduce::{Accumulable, REDUCED, ReadMap, ReduceWorkItem};
use cubecl::tile::Dimension;
use cubecl::{self as cubecl, cube, prelude::*};

/// `line` as `map` reads it.
#[cube(harness)]
fn read_mapped<Acc: Numeric, N: Size>(
    line: Vector<Acc, N>,
    #[comptime] map: ReadMap,
) -> Vector<Acc, N> {
    match map {
        ReadMap::AsRead => line,
        ReadMap::Abs => line.abs(),
        ReadMap::NonZero => select_many(
            line.not_equal(&Vector::new(Acc::from_int(0))),
            Vector::new(Acc::from_int(1)),
            Vector::new(Acc::from_int(0)),
        ),
    }
}

/// `read`, a line of a row in `In`, mapped as `item`'s operation reads it and accumulated in `Acc`
/// into `acc` as line `offset + line` of its row, a row of `values` values.
#[cube]
pub fn accumulate_read<In: Numeric, Acc: Numeric, N: Size, C: Accumulable<Acc, N>>(
    acc: &mut C,
    read: Vector<In, N>,
    offset: usize,
    line: usize,
    values: usize,
    #[comptime] item: ReduceWorkItem,
) {
    let operation = item.operation;
    let mapped = read_mapped::<Acc, N>(Vector::<Acc, N>::cast_from(read), operation.read_map());
    // Only a carrier that keeps indices reads them: the others take a constant.
    let indices = match comptime!(operation.carrier().carries_indices()) {
        true => lane_indices::<N>(offset + line, values, item.lines_along),
        false => Vector::new(0u32),
    };
    C::accumulate(acc, mapped, indices, operation.monoid());
}

/// The index of each lane of the line read `line_index` lines into a row of `values` values: along
/// the row (`lines_along` the reduced dimension), consecutive values; across rows, the line's own
/// position, each lane in its own row. A lane past the row's end reads the identity, so it takes
/// the identity's index, `u32::MAX`, which every read value's beats.
#[cube(harness)]
fn lane_indices<N: Size>(
    line_index: usize,
    values: usize,
    #[comptime] lines_along: Dimension,
) -> Vector<u32, N> {
    let positions = match comptime!(lines_along == REDUCED) {
        true => consecutive_indices_of_line::<N>(line_index),
        false => Vector::new(line_index as u32),
    };
    // Unchecked on this hot path: an index carrier's row holds fewer than `u32::MAX` values (the
    // work item's Assumption), so the casts keep every position; other carriers drop the indices.
    let within = positions.less_than(&Vector::new(values as u32));
    select_many(within, positions, Vector::new(u32::MAX))
}

/// The values of a row `item` reads as `lines` lines `N` lanes wide.
#[cube(harness)]
pub fn row_value_count<N: Size>(lines: usize, #[comptime] item: ReduceWorkItem) -> usize {
    let width = N::value();
    lines * comptime!(item.row_lanes_at_lane_count(width))
}

/// The indices of the `N` consecutive values of the line read `line_index` lines into a row.
#[cube]
fn consecutive_indices_of_line<N: Size>(line_index: usize) -> Vector<u32, N> {
    let width = N::value();
    let mut indices = Vector::<u32, N>::new((line_index * width) as u32);
    #[unroll]
    for lane in 0..width {
        indices.insert(lane, (line_index * width + lane) as u32);
    }
    indices
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reduce::{BATCH, ReduceOperation};
    use cubecl::TestRuntime;

    /// `line` read into a sum of magnitudes' carrier that holds one.
    #[cube(harness)]
    fn accumulated<N: Size>(line: Vector<i32, N>) -> Vector<f32, N> {
        let mut acc = Vector::<f32, N>::new(1.0);
        accumulate_read::<i32, f32, N, Vector<f32, N>>(
            &mut acc,
            line,
            0,
            0,
            4,
            comptime!(ReduceWorkItem::along_f32(ReduceOperation::MaxAbs)),
        );
        acc
    }

    /// Read in its own element, mapped, and combined under the operation's monoid.
    #[test]
    fn a_line_read_is_cast_mapped_and_accumulated() {
        let acc = accumulated::harness::<TestRuntime, Const<4>>(&[-3, 0, 2, -1]);
        assert_eq!(acc, [3.0, 1.0, 2.0, 1.0]);
    }

    #[test]
    fn as_read_keeps_every_value() {
        let read = read_mapped::harness::<TestRuntime, f32, Const<4>>(
            &[-2.0, 0.0, 0.5, 3.0],
            ReadMap::AsRead,
        );
        assert_eq!(read, [-2.0, 0.0, 0.5, 3.0]);
    }

    /// The negative zero too.
    #[test]
    fn abs_reads_each_magnitude() {
        let read = read_mapped::harness::<TestRuntime, f32, Const<4>>(
            &[-2.0, 0.0, 0.5, -0.0],
            ReadMap::Abs,
        );
        assert_eq!(read, [2.0, 0.0, 0.5, 0.0]);
    }

    /// A zero, a negative, a fraction and a negative zero: one wherever the value is not zero.
    #[test]
    fn non_zero_reads_one_where_the_value_is_not_zero() {
        let read = read_mapped::harness::<TestRuntime, f32, Const<4>>(
            &[0.0, -2.0, 0.5, -0.0],
            ReadMap::NonZero,
        );
        assert_eq!(read, [0.0, 1.0, 1.0, 0.0]);
    }

    /// The third line of a row whose four lanes all hold its values: the row's values 8 to 11.
    #[test]
    fn a_line_along_a_row_indexes_its_values() {
        let indices = lane_indices::harness::<TestRuntime, Const<4>>(2, 12, REDUCED);
        assert_eq!(indices, [8, 9, 10, 11]);
    }

    /// The third line where each lane is its own row's: every lane at its row's third value.
    #[test]
    fn a_line_across_rows_indexes_its_position() {
        let indices = lane_indices::harness::<TestRuntime, Const<4>>(2, 3, BATCH);
        assert_eq!(indices, [2, 2, 2, 2]);
    }

    /// The third line of a row of ten values, four a line: its last two lanes lie past the row.
    #[test]
    fn a_lane_past_the_row_takes_the_identitys_index() {
        let indices = lane_indices::harness::<TestRuntime, Const<4>>(2, 10, REDUCED);
        assert_eq!(indices, [8, 9, u32::MAX, u32::MAX]);
    }

    /// Three lines along a row, four lanes of it a line.
    #[test]
    fn lines_along_a_row_hold_their_lanes_values() {
        let item = ReduceWorkItem::along_f32(ReduceOperation::Sum);
        assert_eq!(
            row_value_count::harness::<TestRuntime, Const<4>>(3, item),
            12
        );
    }

    /// Three lines across rows: a value of each row a line.
    #[test]
    fn lines_across_rows_hold_a_value_each() {
        let item = ReduceWorkItem {
            lines_along: BATCH,
            ..ReduceWorkItem::along_f32(ReduceOperation::Sum)
        };
        assert_eq!(
            row_value_count::harness::<TestRuntime, Const<4>>(3, item),
            3
        );
    }

    /// The fourth line where each lane is its own row's, the rows three values long.
    #[test]
    fn a_line_past_the_rows_takes_the_identitys_index() {
        let indices = lane_indices::harness::<TestRuntime, Const<4>>(3, 3, BATCH);
        assert_eq!(indices, [u32::MAX; 4]);
    }
}
