use crate::reduce::write::UnitLinesWriteMicrokernel;
use crate::reduce::{Accumulable, ReduceWorkItem};
use cubecl::tile::Tile;
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};

/// One unit writing what its carrier keeps to its window of the output: each slot's line, the
/// values divided by the row's length for a mean, the indices beside them where its item writes
/// both. Where a line's lanes hold one row, they are combined first and the row
/// written as one cell a slot; where each lane is its own row's, the lines are written as they are.
///
/// Every reduce microkernel hands it the carrier its scope met and the window of its owner's rows.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UnitCarrierWriteMicrokernel {
    #[cube(comptime)]
    item: ReduceWorkItem,
}

impl UnitCarrierWriteMicrokernel {
    /// The write of `item`'s carriers.
    pub fn from_item(item: ReduceWorkItem) -> Self {
        Self { item }
    }
}

#[cube]
impl UnitCarrierWriteMicrokernel {
    /// `acc`, one unit's carrier, written to `out` and `indices`, `values` the values each of its
    /// rows holds.
    ///
    /// # Assumptions
    ///
    /// - Those of [`ReduceWorkItem`](crate::reduce::ReduceWorkItem), of its item.
    ///
    /// # Guarantees
    ///
    /// - Each row's cells of `out` hold `acc`'s result, a mean divided by `values`, and `indices`
    ///   its indices where the item writes both.
    /// - It issues no barrier.
    ///
    /// # Panics
    ///
    /// When the kernel compiles, where the item breaks
    /// [`ReduceWorkItem`](crate::reduce::ReduceWorkItem)'s Assumptions on `indices`: a tile handed
    /// where the item writes no indices, none where it writes them, or writes its operation does
    /// not allow.
    pub fn write<Out: Numeric, Idx: Numeric, Acc: Numeric, N: Size, C: Accumulable<Acc, N>>(
        &self,
        acc: C,
        out: &mut Tile,
        indices: &ComptimeOption<Tile>,
        values: usize,
    ) {
        unit_carrier_write_microkernel::<Out, Idx, Acc, N, C>(acc, out, indices, values, self.item)
    }
}

/// Where a line's lanes hold one row (more than one lane of it), the lanes are combined into the
/// row's carrier first and each slot written as one cell; the whole line, a row a lane, otherwise.
#[cube]
fn unit_carrier_write_microkernel<
    Out: Numeric,
    Idx: Numeric,
    Acc: Numeric,
    N: Size,
    C: Accumulable<Acc, N>,
>(
    acc: C,
    out: &mut Tile,
    indices: &ComptimeOption<Tile>,
    values: usize,
    #[comptime] item: ReduceWorkItem,
) {
    let width = N::value();
    let lines = comptime!(UnitLinesWriteMicrokernel::from_item(item));
    match comptime!(item.row_lanes_at_lane_count(width) > 1) {
        true => lines.runtime().write::<Out, Idx, Acc, N, Const<1>, C>(
            C::one_row(acc, item.operation.monoid()),
            out,
            indices,
            values,
        ),
        false => lines
            .runtime()
            .write::<Out, Idx, Acc, N, N, C>(acc, out, indices, values),
    }
}

#[cfg(test)]
mod tests {

    use crate::reduce::testing::UnitCarrierMicrokernelLauncher;

    /// Rows of four values, one line each: its lanes combined into the row's cell.
    mod along_one_line_four_wide {
        use super::*;
        use crate::reduce::ReduceOperation;
        reduce_tests!(UnitCarrierMicrokernelLauncher, Along, 4, 4, Plain, [
            sum: ReduceOperation::Sum,
            prod: ReduceOperation::Prod,
            mean: ReduceOperation::Mean,
            max: ReduceOperation::Max,
            min: ReduceOperation::Min,
        ]);
    }

    /// Rows of one value, four rows a line: the line written as it is, a row a lane.
    mod across_one_value_four_wide {
        use super::*;
        use crate::reduce::ReduceOperation;
        reduce_tests!(UnitCarrierMicrokernelLauncher, Across, 1, 4, Plain, [
            sum: ReduceOperation::Sum,
            prod: ReduceOperation::Prod,
            mean: ReduceOperation::Mean,
            max: ReduceOperation::Max,
            min: ReduceOperation::Min,
        ]);
    }
}
