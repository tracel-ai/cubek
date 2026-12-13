use crate::reduce::accumulator::row_value_count;
use crate::reduce::read::UnitStridedReduceMicrokernel;
use crate::reduce::write::UnitRegionWriteMicrokernel;
use crate::reduce::{Accumulable, ReduceWorkItem};
use cubecl::tile::space::UnitShare;
use cubecl::tile::{Region, Tile};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};

/// Rows reduced by one plane, read one line of rows wide: its lanes read
/// the lines in turns and meet across the plane.
///
/// [`PlaneShuffleReduceMicrokernel`](crate::reduce::plane::PlaneShuffleReduceMicrokernel) runs it
/// where its units lie across one line.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneLineReduceMicrokernel {
    #[cube(comptime)]
    item: ReduceWorkItem,
    #[cube(comptime)]
    lanes: usize,
}

impl PlaneLineReduceMicrokernel {
    /// The read of `item`'s rows by a plane of `lanes` units.
    pub fn new(item: ReduceWorkItem, lanes: usize) -> Self {
        Self { item, lanes }
    }
}

#[cube]
impl PlaneLineReduceMicrokernel {
    /// As [`PlaneShuffleReduceMicrokernel::reduce`](crate::reduce::plane::PlaneShuffleReduceMicrokernel::reduce),
    /// one line of rows wide.
    ///
    /// # Assumptions
    ///
    /// - Those of [`ReduceWorkItem`](crate::reduce::ReduceWorkItem), of its item.
    /// - The plane that runs it is as wide as the lanes it was built with ([`new`](Self::new)),
    ///   the width the device commits to.
    ///
    /// # Guarantees
    ///
    /// - Each row's result is in its cells of `out` (`k` for a top-k), and its indices in
    ///   `indices` where the item writes both.
    /// - The plane's units meet across it in its instructions: it issues no barrier.
    ///
    /// # Panics
    ///
    /// When the kernel compiles, where the item breaks
    /// [`ReduceWorkItem`](crate::reduce::ReduceWorkItem)'s Assumptions on `indices`: a tile handed
    /// where the item writes no indices, none where it writes them, or writes its operation does
    /// not allow.
    pub fn reduce<
        In: Numeric,
        Acc: Numeric,
        Out: Numeric,
        Idx: Numeric,
        N: Size,
        C: Accumulable<Acc, N>,
    >(
        &self,
        plane: &Region,
        input: &Tile,
        out: &Tile,
        indices: &ComptimeOption<Tile>,
    ) {
        plane_line_reduce_microkernel::<In, Acc, Out, Idx, N, C>(
            plane, input, out, indices, self.item, self.lanes,
        )
    }
}

/// Each lane accumulates every `lanes`-th line of the plane's window, consecutive lanes reading
/// consecutive lines, the lanes meet across the plane
/// ([`Carrier::across`](cubecl::tile::Carrier::across)) and the first lane writes the total.
#[cube]
fn plane_line_reduce_microkernel<
    In: Numeric,
    Acc: Numeric,
    Out: Numeric,
    Idx: Numeric,
    N: Size,
    C: Accumulable<Acc, N>,
>(
    plane: &Region,
    input: &Tile,
    out: &Tile,
    indices: &ComptimeOption<Tile>,
    #[comptime] item: ReduceWorkItem,
    #[comptime] lanes: usize,
) {
    let window = input.at(plane);
    let lines = window.flat::<In, N>().shape();
    let values = row_value_count::<N>(lines, item);
    let read = comptime!(UnitStridedReduceMicrokernel::new(item, lanes))
        .runtime()
        .reduce::<In, Acc, N, C>(&window, UNIT_POS_PLANE as usize, 0, values);
    let total = C::across(read.carrier, UnitShare::Plane, item.operation.monoid());
    comptime!(UnitRegionWriteMicrokernel::from_item(item))
        .runtime()
        .write::<Out, Idx, Acc, N, C>(
            plane,
            total,
            out,
            indices,
            read.value_count,
            UNIT_POS_PLANE == 0,
        );
}

#[cfg(test)]
mod tests {

    use crate::reduce::testing::PlaneLineMicrokernelLauncher;

    /// The plane's read one line of rows wide, 300 values long along the reduced dimension, four values
    /// a line.
    mod line_along_300_long_four_wide {
        use super::*;
        every_operation!(PlaneLineMicrokernelLauncher, Along, 300, 4);
    }

    /// The plane's read one line of rows wide, 37 values long across the reduced dimension, each lane
    /// its own row.
    mod line_across_37_long_four_wide {
        use super::*;
        every_operation!(PlaneLineMicrokernelLauncher, Across, 37, 4);
    }
}
