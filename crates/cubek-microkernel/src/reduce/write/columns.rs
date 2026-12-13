use crate::reduce::write::UnitRegionWriteMicrokernel;
use crate::reduce::{Accumulable, REDUCED, ReduceWorkItem};
use cubecl::tile::{Region, Tile};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};

/// The write that ends a read [`UnitWalkReduceMicrokernel`](crate::reduce::read::UnitWalkReduceMicrokernel)
/// shares: each column of rows' carrier written to its cell of the output by the column's unit at
/// the start of the reduced dimension in the walk's first step, one write a column, a row a lane.
///
/// A column's units call it once they met: the write is the group's, by its first unit.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UnitGroupColumnWriteMicrokernel {
    #[cube(comptime)]
    item: ReduceWorkItem,
}

impl UnitGroupColumnWriteMicrokernel {
    /// The write of `item`'s columns.
    pub fn from_item(item: ReduceWorkItem) -> Self {
        Self { item }
    }
}

#[cube]
impl UnitGroupColumnWriteMicrokernel {
    /// `total`, a column of rows' carrier, written to `out` and `indices`, `values` the values
    /// each row holds.
    ///
    /// # Assumptions
    ///
    /// - Those of [`ReduceWorkItem`](crate::reduce::ReduceWorkItem), of its item.
    /// - Its item's lines run across the reduced dimension, each lane its own row's.
    /// - `out`'s tile masks every write past its operand's edge.
    ///
    /// # Guarantees
    ///
    /// - The column's first unit writes `total`'s result, a mean divided by `values`, to the cell
    ///   of `out` `region`'s walk gives it, and its indices to `indices` where the item writes
    ///   both.
    /// - It issues no barrier, and the column's other units touch nothing.
    ///
    /// # Panics
    ///
    /// When the kernel compiles, where the item breaks
    /// [`ReduceWorkItem`](crate::reduce::ReduceWorkItem)'s Assumptions on `indices`: a tile handed
    /// where the item writes no indices, none where it writes them, or writes its operation does
    /// not allow.
    pub fn write<
        Out: Numeric,
        Idx: Numeric,
        Acc: Numeric,
        N: Size,
        C: Accumulable<Acc, N> + Clone,
    >(
        &self,
        region: &Region,
        total: C,
        out: &Tile,
        indices: &ComptimeOption<Tile>,
        values: usize,
    ) {
        unit_group_column_write_microkernel::<Out, Idx, Acc, N, C>(
            region, total, out, indices, values, self.item,
        )
    }
}

/// One write a column, a row a lane.
#[cube]
fn unit_group_column_write_microkernel<
    Out: Numeric,
    Idx: Numeric,
    Acc: Numeric,
    N: Size,
    C: Accumulable<Acc, N> + Clone,
>(
    region: &Region,
    total: C,
    out: &Tile,
    indices: &ComptimeOption<Tile>,
    values: usize,
    #[comptime] item: ReduceWorkItem,
) {
    let write = comptime!(UnitRegionWriteMicrokernel::from_item(item));
    for unit in region.walk().region(0).leaves() {
        write.runtime().write::<Out, Idx, Acc, N, C>(
            &unit,
            total.clone(),
            out,
            indices,
            values,
            unit.origin(REDUCED) == 0,
        );
    }
}

#[cfg(test)]
mod tests {

    use crate::reduce::testing::UnitGroupColumnMicrokernelLauncher;

    /// Each column's first unit's line of rows 300 values long, written as it is, a row a lane.
    mod walk_across_300_long_four_wide {
        use super::*;
        use crate::reduce::ReduceOperation;
        reduce_tests!(UnitGroupColumnMicrokernelLauncher::new(2), Across, 300, 4, Plain, [
            sum: ReduceOperation::Sum,
            mean: ReduceOperation::Mean,
            max: ReduceOperation::Max,
        ]);
    }
}
