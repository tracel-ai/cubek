use crate::reduce::columns::RowColumns;
use crate::reduce::read::UnitWalkReduceMicrokernel;
use crate::reduce::write::UnitGroupColumnWriteMicrokernel;
use crate::reduce::{Accumulable, REDUCED, ReduceWorkItem};
use cubecl::tile::space::UnitShare;
use cubecl::tile::{Dimension, Levels, Region, Tile};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};

/// Rows reduced by one plane, read several lines of rows wide: a column of units a line, each
/// column's units taking the reduced dimension in turns and meeting within it.
///
/// [`PlaneShuffleReduceMicrokernel`](crate::reduce::plane::PlaneShuffleReduceMicrokernel) runs it
/// where its units lie across several lines.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneColumnsReduceMicrokernel {
    #[cube(comptime)]
    item: ReduceWorkItem,
    #[cube(comptime)]
    lanes: usize,
    #[cube(comptime)]
    columns: usize,
}

impl PlaneColumnsReduceMicrokernel {
    /// # Assumptions
    ///
    /// - `lanes` and `columns` are powers of two, `columns` at most `lanes`.
    /// - `item`'s lines run across the reduced dimension, each lane its own row's.
    ///
    /// # Panics
    ///
    /// - Where `columns` do not spread over `lanes`: either is no power of two, or `columns`
    ///   exceeds `lanes`.
    /// - Where `item`'s lines run along the reduced dimension.
    pub fn new(item: ReduceWorkItem, lanes: usize, columns: usize) -> Self {
        assert!(
            RowColumns {
                lane_count: lanes,
                column_count: columns,
            }
            .spreads(),
            "PlaneColumnsReduceMicrokernel: {columns} columns of {lanes} lanes"
        );
        assert!(
            item.lines_along != REDUCED,
            "PlaneColumnsReduceMicrokernel: lines along the reduced dimension"
        );
        Self {
            item,
            lanes,
            columns,
        }
    }

    /// The levels below its plane from `owner`, the box of rows one line wide a row's window holds.
    pub fn levels(&self, owner: &[(Dimension, usize)]) -> Levels {
        RowColumns {
            lane_count: self.lanes,
            column_count: self.columns,
        }
        .plane_columns(owner)
    }
}

#[cube]
impl PlaneColumnsReduceMicrokernel {
    /// As [`PlaneShuffleReduceMicrokernel::reduce`](crate::reduce::plane::PlaneShuffleReduceMicrokernel::reduce),
    /// several lines of rows wide. Each column's units meet within it in the plane's instructions;
    /// it issues no barrier.
    ///
    /// # Assumptions
    ///
    /// - Those of [`ReduceWorkItem`](crate::reduce::ReduceWorkItem), of its item.
    /// - Its item's lines run across the reduced dimension, each lane its own row's.
    /// - The plane that runs it is as wide as the lanes it was built with ([`new`](Self::new)),
    ///   the width the device commits to, and `plane` is a region of the levels
    ///   [`levels`](PlaneColumnsReduceMicrokernel::levels) states.
    ///
    /// # Panics
    ///
    /// When the kernel compiles, where the item breaks
    /// [`ReduceWorkItem`](crate::reduce::ReduceWorkItem)'s Assumptions on `indices`: a tile handed
    /// where the item writes no indices, none where it writes them, or indices written that its
    /// carrier does not keep.
    pub fn reduce<
        In: Numeric,
        Acc: Numeric,
        Out: Numeric,
        Idx: Numeric,
        N: Size,
        C: Accumulable<Acc, N> + Clone,
    >(
        &self,
        plane: &Region,
        input: &Tile,
        out: &Tile,
        indices: &ComptimeOption<Tile>,
    ) {
        plane_columns_reduce_microkernel::<In, Acc, Out, Idx, N, C>(
            plane,
            input,
            out,
            indices,
            self.item,
            self.lanes,
            self.columns,
        )
    }
}

/// Each column's units take its lines in turns as `plane`'s walk gives them, so one load reads whole
/// transactions, and meet within the column. They hold the low bits of the lane, as `plane`'s units
/// level lays the reduced dimension innermost, so a column meets across those bits alone.
#[cube]
fn plane_columns_reduce_microkernel<
    In: Numeric,
    Acc: Numeric,
    Out: Numeric,
    Idx: Numeric,
    N: Size,
    C: Accumulable<Acc, N> + Clone,
>(
    plane: &Region,
    input: &Tile,
    out: &Tile,
    indices: &ComptimeOption<Tile>,
    #[comptime] item: ReduceWorkItem,
    #[comptime] lanes: usize,
    #[comptime] columns: usize,
) {
    let per_column = comptime!(lanes / columns);
    let read = comptime!(UnitWalkReduceMicrokernel::new(item, per_column, columns))
        .runtime()
        .reduce::<In, Acc, N, C>(plane, input);
    let column = comptime!(UnitShare::Group {
        unit_bits: per_column - 1
    });
    let total = C::across(read.carrier, column, item.operation.monoid());
    comptime!(UnitGroupColumnWriteMicrokernel::new(item))
        .runtime()
        .write::<Out, Idx, Acc, N, C>(plane, total, out, indices, read.value_count);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reduce::testing::PlaneColumnsMicrokernelLauncher;
    use crate::reduce::{BATCH, ReduceOperation};

    const LANE_COUNT: usize = 32;

    /// A sum of f32 values, its lines across the reduced dimension.
    fn across() -> ReduceWorkItem {
        ReduceWorkItem {
            lines_along: BATCH,
            ..ReduceWorkItem::along_f32(ReduceOperation::Sum)
        }
    }

    #[test]
    #[should_panic(expected = "3 columns of 32 lanes")]
    fn columns_that_are_no_power_of_two_panic() {
        PlaneColumnsReduceMicrokernel::new(across(), LANE_COUNT, 3);
    }

    #[test]
    #[should_panic(expected = "lines along the reduced dimension")]
    fn lines_along_the_row_panic() {
        PlaneColumnsReduceMicrokernel::new(
            ReduceWorkItem::along_f32(ReduceOperation::Sum),
            LANE_COUNT,
            2,
        );
    }

    /// The plane's read two lines of rows wide, 300 values long across the reduced dimension, each lane
    /// its own row.
    mod columns_across_300_long_four_wide {
        use super::*;
        every_operation!(PlaneColumnsMicrokernelLauncher::new(2), Across, 300, 4);
    }
}
