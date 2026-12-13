use crate::reduce::write::UnitCarrierWriteMicrokernel;
use crate::reduce::{Accumulable, ReduceWorkItem};
use cubecl::tile::Tile;
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};

/// One unit reducing the partials several cubes stored of its rows
/// ([`UnitPartialStoreMicrokernel`](crate::reduce::write::UnitPartialStoreMicrokernel)): each
/// partial loaded back into its carrier, the carriers combined and the rows written.
///
/// The hypercube's last cube to finish runs it on one unit.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UnitPartialsReduceMicrokernel {
    #[cube(comptime)]
    item: ReduceWorkItem,
}

impl UnitPartialsReduceMicrokernel {
    /// The merge of `item`'s partials.
    pub fn from_item(item: ReduceWorkItem) -> Self {
        Self { item }
    }
}

#[cube]
impl UnitPartialsReduceMicrokernel {
    /// The first `parts` partials of `partials` and `partial_indices` reduced into `out` and
    /// `indices` by one unit, `values` the values each of the rows holds.
    ///
    /// # Assumptions
    ///
    /// - Those of [`ReduceWorkItem`](crate::reduce::ReduceWorkItem), of its item.
    ///
    /// # Guarantees
    ///
    /// - Each row's cells of `out` hold the partials' merged result, a mean divided by `values`,
    ///   and `indices` its indices where the item writes both.
    /// - It issues no barrier.
    ///
    /// # Panics
    ///
    /// When the kernel compiles, where the item breaks
    /// [`ReduceWorkItem`](crate::reduce::ReduceWorkItem)'s Assumptions on `indices` (a tile handed
    /// where the item writes no indices, none where it writes them, or writes its operation does
    /// not allow) or on `partial_indices` (a tile handed where its carrier keeps no
    /// indices, or none where it keeps them).
    pub fn reduce<Out: Numeric, Idx: Numeric, Acc: Numeric, N: Size, C: Accumulable<Acc, N>>(
        &self,
        partials: &Tile,
        partial_indices: &ComptimeOption<Tile>,
        parts: usize,
        out: &mut Tile,
        indices: &ComptimeOption<Tile>,
        values: usize,
    ) {
        unit_partials_reduce_microkernel::<Out, Idx, Acc, N, C>(
            partials,
            partial_indices,
            parts,
            out,
            indices,
            values,
            self.item,
        )
    }
}

/// The carriers combine in the order their partials lie.
#[cube]
fn unit_partials_reduce_microkernel<
    Out: Numeric,
    Idx: Numeric,
    Acc: Numeric,
    N: Size,
    C: Accumulable<Acc, N>,
>(
    partials: &Tile,
    partial_indices: &ComptimeOption<Tile>,
    parts: usize,
    out: &mut Tile,
    indices: &ComptimeOption<Tile>,
    values: usize,
    #[comptime] item: ReduceWorkItem,
) {
    let monoid = item.operation.monoid();
    let slots = item.operation.written_per_row();
    let handed = partial_indices.is_some();
    comptime!(assert!(
        item.takes_partial_indices(handed),
        "UnitPartialsReduceMicrokernel: {:?} takes its partials' indices exactly where it keeps any",
        item.operation.carrier()
    ));

    let value_lines = partials.flat::<Acc, N>();
    let mut merged = C::identity(monoid);
    for part in 0..parts {
        let mut stored = C::identity(monoid);
        #[unroll]
        for slot in 0..slots {
            let line = part * slots + slot;
            #[comptime]
            let index = match partial_indices {
                ComptimeOption::Some(tile) => tile.flat::<u32, N>().read(line),
                ComptimeOption::None => Vector::new(0u32),
            };
            C::set_line(&mut stored, slot, value_lines.read(line), index);
        }
        merged = C::combine(merged, stored, monoid);
    }

    comptime!(UnitCarrierWriteMicrokernel::from_item(item))
        .runtime()
        .write::<Out, Idx, Acc, N, C>(merged, out, indices, values);
}

#[cfg(test)]
mod tests {

    use crate::reduce::testing::UnitPartialsMicrokernelLauncher;

    /// Nine partials of four lanes of one row each.
    mod partials_along_36_long_four_wide {
        use super::*;
        use crate::reduce::ReduceOperation;
        reduce_tests!(UnitPartialsMicrokernelLauncher, Along, 36, 4, Plain, [
            sum: ReduceOperation::Sum,
            prod: ReduceOperation::Prod,
            mean: ReduceOperation::Mean,
            max: ReduceOperation::Max,
            min: ReduceOperation::Min,
        ]);
    }

    /// Thirty-seven partials, each lane its own row.
    mod partials_across_37_long_four_wide {
        use super::*;
        use crate::reduce::ReduceOperation;
        reduce_tests!(UnitPartialsMicrokernelLauncher, Across, 37, 4, Plain, [
            sum: ReduceOperation::Sum,
            mean: ReduceOperation::Mean,
            max: ReduceOperation::Max,
        ]);
    }
}
