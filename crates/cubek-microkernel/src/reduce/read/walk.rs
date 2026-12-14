use crate::reduce::accumulator::accumulate_read;
use crate::reduce::read::RowsRead;
use crate::reduce::{Accumulable, REDUCED, ReduceWorkItem};
use cubecl::tile::{Region, Tile};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};

/// One unit's share of rows its plane or its cube reads with its units across them: the cells
/// a region's walk gives it, accumulated into its carrier, each as its position along the reduced dimension.
///
/// [`UnitStridedReduceMicrokernel`](crate::reduce::read::UnitStridedReduceMicrokernel) is its twin
/// where the units read one line of rows.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UnitWalkReduceMicrokernel {
    #[cube(comptime)]
    item: ReduceWorkItem,
    /// The positions of the reduced dimension one step of the walk covers.
    #[cube(comptime)]
    per_step: usize,
    /// The lines of rows the units lie across.
    #[cube(comptime)]
    columns: usize,
}

impl UnitWalkReduceMicrokernel {
    /// One unit's walk of `item`'s rows, `columns` lines of them, `per_step` positions of the
    /// reduced dimension a step.
    pub fn new(item: ReduceWorkItem, per_step: usize, columns: usize) -> Self {
        Self {
            item,
            per_step,
            columns,
        }
    }
}

#[cube]
impl UnitWalkReduceMicrokernel {
    /// The cells of `input` `region`'s walk gives this unit, read by it alone.
    ///
    /// # Assumptions
    ///
    /// - Those of [`ReduceWorkItem`](crate::reduce::ReduceWorkItem), of its item.
    /// - Its item's lines run across the reduced dimension, each lane its own row's.
    ///
    /// # Guarantees
    ///
    /// - Its carrier holds those cells accumulated from the identity, and its value count is the
    ///   values each of its rows holds.
    /// - It issues no barrier.
    pub fn reduce<In: Numeric, Acc: Numeric, N: Size, C: Accumulable<Acc, N>>(
        &self,
        region: &Region,
        input: &Tile,
    ) -> RowsRead<C> {
        unit_walk_reduce_microkernel::<In, Acc, N, C>(
            region,
            input,
            self.item,
            self.per_step,
            self.columns,
        )
    }
}

/// Every step but the last reads without a check, as the strided read's do.
#[cube]
fn unit_walk_reduce_microkernel<In: Numeric, Acc: Numeric, N: Size, C: Accumulable<Acc, N>>(
    region: &Region,
    input: &Tile,
    #[comptime] item: ReduceWorkItem,
    #[comptime] per_step: usize,
    #[comptime] columns: usize,
) -> RowsRead<C> {
    let walk = region.walk();
    let window = input.at(region);
    let values = window.flat::<In, N>().shape() / columns;
    let full_steps = values / per_step;
    let mut acc = C::identity(item.operation.monoid());
    let first_cell = 0usize;
    for step in 0..full_steps {
        for unit in walk.region(step).leaves() {
            let cell = input.at(&unit);
            let line = cell.flat::<In, N>().read(first_cell);
            let position = unit.origin(REDUCED);
            accumulate_read::<In, Acc, N, C>(&mut acc, line, position, first_cell, values, item);
        }
    }

    // The step the rows' end cuts short, where one is: each unit checks its own position.
    for step in full_steps..values.div_ceil(per_step) {
        for unit in walk.region(step).leaves() {
            let cell = input.at(&unit);
            let lines = cell.flat::<In, N>();
            let position = unit.origin(REDUCED);
            if position < values {
                accumulate_read::<In, Acc, N, C>(
                    &mut acc,
                    lines.read(first_cell),
                    position,
                    first_cell,
                    values,
                    item,
                );
            }
        }
    }
    RowsRead::<C> {
        carrier: acc,
        value_count: values,
    }
}

#[cfg(test)]
mod tests {

    use crate::reduce::testing::UnitWalkMicrokernelLauncher;

    /// Walked across rows 300 values long, each lane its own row: the last step of the walk is cut
    /// short.
    mod walk_across_300_long_four_wide {
        use super::*;
        use crate::reduce::ReduceOperation;
        reduce_tests!(UnitWalkMicrokernelLauncher::new(2), Across, 300, 4, Plain, [
            sum: ReduceOperation::Sum,
            prod: ReduceOperation::Prod,
            max: ReduceOperation::Max,
            min: ReduceOperation::Min,
            max_abs: ReduceOperation::MaxAbs,
            any: ReduceOperation::Any,
            all: ReduceOperation::All,
        ]);
    }

    /// Walked across rows 320 values long, no step of the walk cut short whatever the plane's width.
    mod walk_across_320_long_four_wide {
        use super::*;
        use crate::reduce::ReduceOperation;
        reduce_tests!(UnitWalkMicrokernelLauncher::new(2), Across, 320, 4, Plain, [
            sum: ReduceOperation::Sum,
        ]);
    }
}
