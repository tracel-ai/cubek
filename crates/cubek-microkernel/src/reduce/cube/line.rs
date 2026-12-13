use crate::reduce::accumulator::row_value_count;
use crate::reduce::cube::CubeStridedReduceMicrokernel;
use crate::reduce::write::UnitRegionWriteMicrokernel;
use crate::reduce::{Accumulable, ReduceWorkItem};
use cubecl::tile::{Region, Tile};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};

/// Rows reduced by one cube, read one line of rows wide, the cube's first unit writing the total.
///
/// [`CubeStagedReduceMicrokernel`](crate::reduce::cube::CubeStagedReduceMicrokernel) runs it where
/// its planes lie across one line.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeLineReduceMicrokernel {
    #[cube(comptime)]
    item: ReduceWorkItem,
    #[cube(comptime)]
    lanes: usize,
    #[cube(comptime)]
    planes: usize,
}

impl CubeLineReduceMicrokernel {
    /// The read of `item`'s rows by a cube of `planes` planes of `lanes` units.
    pub fn new(item: ReduceWorkItem, lanes: usize, planes: usize) -> Self {
        Self {
            item,
            lanes,
            planes,
        }
    }
}

#[cube]
impl CubeLineReduceMicrokernel {
    /// As [`CubeStagedReduceMicrokernel::reduce`](crate::reduce::cube::CubeStagedReduceMicrokernel::reduce),
    /// one line of rows wide.
    ///
    /// # Assumptions
    ///
    /// - Those of [`ReduceWorkItem`](crate::reduce::ReduceWorkItem), of its item.
    /// - The cube that runs it holds the planes it was built with ([`new`](Self::new)), each as
    ///   wide as the lanes it was built with, the width the device commits to.
    ///
    /// # Guarantees
    ///
    /// - Each row's result is in its cells of `out` (`k` for a top-k), and its indices in
    ///   `indices` where the item writes both.
    /// - Its barriers span the cube, every unit of which reaches them.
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
        cube: &Region,
        input: &Tile,
        out: &Tile,
        indices: &ComptimeOption<Tile>,
    ) {
        cube_line_reduce_microkernel::<In, Acc, Out, Idx, N, C>(
            cube,
            input,
            out,
            indices,
            self.item,
            self.lanes,
            self.planes,
        )
    }
}

/// The cube reduces its window as
/// [`CubeStridedReduceMicrokernel`](crate::reduce::cube::CubeStridedReduceMicrokernel) does, and its
/// first unit writes the total.
#[cube]
fn cube_line_reduce_microkernel<
    In: Numeric,
    Acc: Numeric,
    Out: Numeric,
    Idx: Numeric,
    N: Size,
    C: Accumulable<Acc, N>,
>(
    cube: &Region,
    input: &Tile,
    out: &Tile,
    indices: &ComptimeOption<Tile>,
    #[comptime] item: ReduceWorkItem,
    #[comptime] lanes: usize,
    #[comptime] planes: usize,
) {
    let window = input.at(cube);
    let lines = window.flat::<In, N>().shape();
    let values = row_value_count::<N>(lines, item);
    let read = comptime!(CubeStridedReduceMicrokernel::new(item, lanes, planes))
        .runtime()
        .reduce::<In, Acc, N, C>(&window, 0, values);
    comptime!(UnitRegionWriteMicrokernel::from_item(item))
        .runtime()
        .write::<Out, Idx, Acc, N, C>(
            cube,
            read.carrier,
            out,
            indices,
            read.value_count,
            UNIT_POS == 0,
        );
}

#[cfg(test)]
mod tests {

    use crate::reduce::testing::CubeLineMicrokernelLauncher;

    /// The cube's read one line of rows wide, 300 values long along the reduced dimension, four values a
    /// line.
    mod line_along_300_long_four_wide {
        use super::*;
        every_operation!(CubeLineMicrokernelLauncher::new(4), Along, 300, 4);
    }

    /// The cube's read one line of rows wide, 37 values long across the reduced dimension, each lane its
    /// own row.
    mod line_across_37_long_four_wide {
        use super::*;
        every_operation!(CubeLineMicrokernelLauncher::new(4), Across, 37, 4);
    }
}
