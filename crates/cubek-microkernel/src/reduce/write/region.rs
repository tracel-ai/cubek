use crate::reduce::write::UnitCarrierWriteMicrokernel;
use crate::reduce::{Accumulable, ReduceWorkItem};
use cubecl::tile::{Region, Tile};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};

/// One unit of a region's owner writing the region's carrier to its cells of the output: the write
/// that ends a read [`UnitStridedReduceMicrokernel`](crate::reduce::read::UnitStridedReduceMicrokernel)
/// shares, after the units meet.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UnitRegionWriteMicrokernel {
    #[cube(comptime)]
    item: ReduceWorkItem,
}

impl UnitRegionWriteMicrokernel {
    /// The write of `item`'s regions.
    pub fn from_item(item: ReduceWorkItem) -> Self {
        Self { item }
    }
}

#[cube]
impl UnitRegionWriteMicrokernel {
    /// `total` written to `region`'s cells of `out` and `indices` by the unit that `writes`, `values`
    /// the values each row holds.
    ///
    /// # Assumptions
    ///
    /// - Those of [`ReduceWorkItem`](crate::reduce::ReduceWorkItem), of its item.
    /// - `region` lies within `out`'s and `indices`' tiles: the write clips nothing.
    ///
    /// # Guarantees
    ///
    /// - The unit that `writes` writes `total`'s result, a mean divided by `values`, to `region`'s
    ///   cells of `out`, and its indices to `indices` where the item writes both.
    /// - It issues no barrier, and every other unit touches nothing.
    ///
    /// # Panics
    ///
    /// When the kernel compiles, where the item breaks
    /// [`ReduceWorkItem`](crate::reduce::ReduceWorkItem)'s Assumptions on `indices`: a tile handed
    /// where the item writes no indices, none where it writes them, or writes its operation does
    /// not allow.
    pub fn write<Out: Numeric, Idx: Numeric, Acc: Numeric, N: Size, C: Accumulable<Acc, N>>(
        &self,
        region: &Region,
        total: C,
        out: &Tile,
        indices: &ComptimeOption<Tile>,
        values: usize,
        writes: bool,
    ) {
        unit_region_write_microkernel::<Out, Idx, Acc, N, C>(
            region, total, out, indices, values, writes, self.item,
        )
    }
}

#[cube]
fn unit_region_write_microkernel<
    Out: Numeric,
    Idx: Numeric,
    Acc: Numeric,
    N: Size,
    C: Accumulable<Acc, N>,
>(
    region: &Region,
    total: C,
    out: &Tile,
    indices: &ComptimeOption<Tile>,
    values: usize,
    writes: bool,
    #[comptime] item: ReduceWorkItem,
) {
    let mut cells = out.at(region);
    let cell_indices = indices.clone().map(|tile| tile.at(region));
    if writes {
        comptime!(UnitCarrierWriteMicrokernel::from_item(item))
            .runtime()
            .write::<Out, Idx, Acc, N, C>(total, &mut cells, &cell_indices, values);
    }
}

#[cfg(test)]
mod tests {

    use crate::reduce::testing::UnitRegionMicrokernelLauncher;

    /// The write of a region's carrier: four values a line, met into the row's cell.
    mod region_along_one_line_four_wide {
        use super::*;
        use crate::reduce::ReduceOperation;
        reduce_tests!(UnitRegionMicrokernelLauncher, Along, 4, 4, Plain, [
            sum: ReduceOperation::Sum,
            mean: ReduceOperation::Mean,
            max: ReduceOperation::Max,
        ]);
    }

    /// The write of a region's carrier, a row a lane.
    mod region_across_one_value_four_wide {
        use super::*;
        use crate::reduce::ReduceOperation;
        reduce_tests!(UnitRegionMicrokernelLauncher, Across, 1, 4, Plain, [
            sum: ReduceOperation::Sum,
            mean: ReduceOperation::Mean,
        ]);
    }
}
