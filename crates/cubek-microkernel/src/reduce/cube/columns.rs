use super::strided::across_planes;
use crate::reduce::columns::RowColumns;
use crate::reduce::read::UnitWalkReduceMicrokernel;
use crate::reduce::write::UnitGroupColumnWriteMicrokernel;
use crate::reduce::{Accumulable, BATCH, REDUCED, ReduceWorkItem};
use cubecl::tile::space::UnitShare;
use cubecl::tile::{Dimension, Levels, Region, Tile};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};

/// Rows reduced by one cube, read several lines of rows wide: a column of each plane's units a line,
/// the column's units of every plane taking the reduced dimension in turns, meeting within their
/// plane, then across planes in shared memory.
///
/// [`CubeStagedReduceMicrokernel`](crate::reduce::cube::CubeStagedReduceMicrokernel) runs it where
/// its planes lie across several lines.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeColumnsReduceMicrokernel {
    #[cube(comptime)]
    item: ReduceWorkItem,
    #[cube(comptime)]
    lanes: usize,
    #[cube(comptime)]
    planes: usize,
    #[cube(comptime)]
    columns: usize,
}

impl CubeColumnsReduceMicrokernel {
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
    pub fn new(item: ReduceWorkItem, lanes: usize, planes: usize, columns: usize) -> Self {
        assert!(
            RowColumns {
                lane_count: lanes,
                column_count: columns,
            }
            .spreads(),
            "CubeColumnsReduceMicrokernel: {columns} columns of {lanes} lanes"
        );
        assert!(
            item.lines_along != REDUCED,
            "CubeColumnsReduceMicrokernel: lines along the reduced dimension"
        );
        Self {
            item,
            lanes,
            planes,
            columns,
        }
    }

    /// The levels below its cube from `owner`, as
    /// [`PlaneColumnsReduceMicrokernel::levels`](crate::reduce::plane::PlaneColumnsReduceMicrokernel::levels)
    /// of each plane.
    pub fn levels(&self, owner: &[(Dimension, usize)]) -> Levels {
        RowColumns {
            lane_count: self.lanes,
            column_count: self.columns,
        }
        .cube_columns(owner, self.planes)
    }
}

#[cube]
impl CubeColumnsReduceMicrokernel {
    /// As [`CubeStagedReduceMicrokernel::reduce`](crate::reduce::cube::CubeStagedReduceMicrokernel::reduce),
    /// several lines of rows wide. Its barriers span the cube, every unit of which reaches them.
    ///
    /// # Assumptions
    ///
    /// - Those of [`ReduceWorkItem`](crate::reduce::ReduceWorkItem), of its item.
    /// - Its item's lines run across the reduced dimension, each lane its own row's.
    /// - The cube that runs it holds the planes it was built with ([`new`](Self::new)), each as
    ///   wide as the lanes it was built with, the width the device commits to, and `cube` is a
    ///   region of the levels [`levels`](CubeColumnsReduceMicrokernel::levels) states.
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
        cube: &Region,
        input: &Tile,
        out: &Tile,
        indices: &ComptimeOption<Tile>,
    ) {
        cube_columns_reduce_microkernel::<In, Acc, Out, Idx, N, C>(
            cube,
            input,
            out,
            indices,
            self.item,
            self.lanes,
            self.planes,
            self.columns,
        )
    }
}

/// A plane's part of a column meets across its lanes' low bits, as the plane's columns do; its unit
/// at the run's start stages the partial, and the planes' columns meet in shared memory
/// ([`across_planes`]).
#[cube]
fn cube_columns_reduce_microkernel<
    In: Numeric,
    Acc: Numeric,
    Out: Numeric,
    Idx: Numeric,
    N: Size,
    C: Accumulable<Acc, N> + Clone,
>(
    cube: &Region,
    input: &Tile,
    out: &Tile,
    indices: &ComptimeOption<Tile>,
    #[comptime] item: ReduceWorkItem,
    #[comptime] lanes: usize,
    #[comptime] planes: usize,
    #[comptime] columns: usize,
) {
    let per_column = comptime!(lanes / columns);
    let per_step = comptime!(lanes * planes / columns);
    let read = comptime!(UnitWalkReduceMicrokernel::new(item, per_step, columns))
        .runtime()
        .reduce::<In, Acc, N, C>(cube, input);
    let column = comptime!(UnitShare::Group {
        unit_bits: per_column - 1
    });
    let plane = C::across(read.carrier, column, item.operation.monoid());
    // The unit's column and its place in it, as the units level states them.
    let mut unit_column = 0usize;
    let mut heads_its_column = false;
    for unit in cube.walk().region(0).leaves() {
        unit_column = unit.coord(BATCH);
        heads_its_column = unit.coord(REDUCED) == 0;
    }
    let total =
        across_planes::<Acc, N, C>(plane, unit_column, heads_its_column, columns, planes, item);
    comptime!(UnitGroupColumnWriteMicrokernel::new(item))
        .runtime()
        .write::<Out, Idx, Acc, N, C>(cube, total, out, indices, read.value_count);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reduce::ReduceOperation;
    use crate::reduce::testing::CubeColumnsMicrokernelLauncher;

    const LANE_COUNT: usize = 32;
    const PLANE_COUNT: usize = 4;

    #[test]
    #[should_panic(expected = "64 columns of 32 lanes")]
    fn more_columns_than_lanes_panic() {
        let across = ReduceWorkItem {
            lines_along: BATCH,
            ..ReduceWorkItem::along_f32(ReduceOperation::Sum)
        };
        CubeColumnsReduceMicrokernel::new(across, LANE_COUNT, PLANE_COUNT, 2 * LANE_COUNT);
    }

    #[test]
    #[should_panic(expected = "lines along the reduced dimension")]
    fn lines_along_the_row_panic() {
        CubeColumnsReduceMicrokernel::new(
            ReduceWorkItem::along_f32(ReduceOperation::Sum),
            LANE_COUNT,
            PLANE_COUNT,
            2,
        );
    }

    /// The cube's read two lines of rows wide, 300 values long across the reduced dimension, each lane
    /// its own row.
    mod columns_across_300_long_four_wide {
        use super::*;
        every_operation!(CubeColumnsMicrokernelLauncher::new(4, 2), Across, 300, 4);
    }
}
