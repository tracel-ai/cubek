use crate::reduce::read::{RowsRead, UnitStridedReduceMicrokernel};
use crate::reduce::{Accumulable, ReduceWorkItem};
use cubecl::tile::Tile;
use cubecl::tile::space::UnitShare;
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};

/// Lines that one cube reads together, its units in turns, and meets into one carrier its
/// first unit is left with.
///
/// It is the read of [`CubeLineReduceMicrokernel`](crate::reduce::cube::CubeLineReduceMicrokernel),
/// whose rows it holds whole, and of
/// [`CubePartialReduceMicrokernel`](crate::reduce::cube::CubePartialReduceMicrokernel), whose part.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStridedReduceMicrokernel {
    #[cube(comptime)]
    item: ReduceWorkItem,
    #[cube(comptime)]
    lanes: usize,
    #[cube(comptime)]
    planes: usize,
}

impl CubeStridedReduceMicrokernel {
    /// The read of `item` by a cube of `planes` planes of `lanes` units.
    ///
    /// # Guarantees
    ///
    /// - Its [`reduce`](Self::reduce) runs on that cube, and its figures count it.
    pub fn new(item: ReduceWorkItem, lanes: usize, planes: usize) -> Self {
        Self {
            item,
            lanes,
            planes,
        }
    }

    /// The units of its cube.
    ///
    /// # Guarantees
    ///
    /// - Its planes times its lanes, the cube its [`reduce`](Self::reduce) runs on.
    pub fn units(&self) -> usize {
        self.lanes * self.planes
    }

    /// Bytes of shared memory it allocates with its lines `width` lanes wide.
    ///
    /// # Guarantees
    ///
    /// - What its [`reduce`](Self::reduce) allocates at that width: one slot of the carrier a
    ///   plane, which its planes meet through, and one line in place of the indices of a carrier
    ///   that keeps none.
    pub fn shared_memory_bytes_at_lane_count(&self, width: usize) -> usize {
        self.item.staged_bytes(self.planes, width)
    }
}

impl core::fmt::Display for CubeStridedReduceMicrokernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "{:?} {:?} lanes={} planes={}",
            self.item.operation, self.item.lines_along, self.lanes, self.planes
        )
    }
}

#[cube]
impl CubeStridedReduceMicrokernel {
    /// The lines of `input` accumulated by the cube into `C`, the line at `l` read as line
    /// `first_line + l` of its row, a row of `values` values. Its barriers span the cube, every
    /// unit of which reaches them.
    ///
    /// # Assumptions
    ///
    /// - Those of [`ReduceWorkItem`](crate::reduce::ReduceWorkItem), of its item.
    /// - The cube that runs it holds the planes it was built with ([`new`](Self::new)), each as
    ///   wide as the lanes it was built with, the width the device commits to.
    /// - Past `values`, `input` reads the edge monoid's identity.
    /// - Its shared memory at the launch's width
    ///   ([`shared_memory_bytes_at_lane_count`](Self::shared_memory_bytes_at_lane_count)) fits the
    ///   device's budget.
    ///
    /// # Guarantees
    ///
    /// - The cube's first unit holds the total; the others hold a partial or the identity.
    pub fn reduce<In: Numeric, Acc: Numeric, N: Size, C: Accumulable<Acc, N>>(
        &self,
        input: &Tile,
        first_line: usize,
        values: usize,
    ) -> RowsRead<C> {
        cube_strided_reduce_microkernel::<In, Acc, N, C>(
            input,
            first_line,
            values,
            self.item,
            self.lanes,
            self.planes,
        )
    }
}

impl CubeStridedReduceMicrokernel {
    pub(crate) fn item(&self) -> ReduceWorkItem {
        self.item
    }
}

/// Consecutive units read consecutive lines, each plane's lanes meet in the plane's instructions and
/// the planes in shared memory ([`across_planes`]).
#[cube]
fn cube_strided_reduce_microkernel<In: Numeric, Acc: Numeric, N: Size, C: Accumulable<Acc, N>>(
    input: &Tile,
    first_line: usize,
    values: usize,
    #[comptime] item: ReduceWorkItem,
    #[comptime] lanes: usize,
    #[comptime] planes: usize,
) -> RowsRead<C> {
    let monoid = item.operation.monoid();
    let unit = PLANE_POS as usize * lanes + UNIT_POS_PLANE as usize;
    let read = comptime!(UnitStridedReduceMicrokernel::new(item, lanes * planes))
        .runtime()
        .reduce::<In, Acc, N, C>(input, unit, first_line, values);

    let plane = C::across(read.carrier, UnitShare::Plane, monoid);
    let one_column = comptime!(1usize);
    let total = across_planes::<Acc, N, C>(plane, 0, UNIT_POS_PLANE == 0, one_column, planes, item);
    RowsRead::<C> {
        carrier: total,
        value_count: read.value_count,
    }
}

/// The partials of the cube's planes, each already met across its own lanes, met in shared
/// memory, one total for each of the `columns` lines of rows its units lie across: the unit of
/// each plane and column where `stages` is set stages its partial, `acc`, in that column's slot of
/// its plane, the cube meets, the first plane's units combine their column's slots, and the cube
/// meets again so the slots may be staged anew. Only the first plane's units are left with their
/// column's total; the others hold the identity.
#[cube]
pub fn across_planes<Acc: Numeric, N: Size, C: Accumulable<Acc, N>>(
    acc: C,
    column: usize,
    stages: bool,
    #[comptime] columns: usize,
    #[comptime] planes: usize,
    #[comptime] item: ReduceWorkItem,
) -> C {
    let operation = item.operation;
    // A partial is its carrier's lines, a slot each, the indices beside where it keeps any.
    let lines = planes * columns * operation.written_per_row();
    let index_lines = comptime!(match operation.carrier().carries_indices() {
        true => lines,
        false => 1,
    });
    let mut values = Shared::<[Vector<Acc, N>]>::new_slice(lines);
    let mut indices = Shared::<[Vector<u32, N>]>::new_slice(index_lines);
    if stages {
        stage_partial::<Acc, N, C>(
            &mut values,
            &mut indices,
            PLANE_POS as usize * columns + column,
            acc,
            item,
        );
    }

    sync_cube();

    let total =
        merged_by_first_plane::<Acc, N, C>(&values, &indices, column, columns, planes, item);

    sync_cube();
    total
}

/// `acc` staged as partial `partial` of `values` and `indices`, its slots' lines side by side.
#[cube]
fn stage_partial<Acc: Numeric, N: Size, C: Accumulable<Acc, N>>(
    values: &mut Shared<[Vector<Acc, N>]>,
    indices: &mut Shared<[Vector<u32, N>]>,
    partial: usize,
    acc: C,
    #[comptime] item: ReduceWorkItem,
) {
    let operation = item.operation;
    let slots = operation.written_per_row();
    let with_indices = operation.carrier().carries_indices();
    #[unroll]
    for slot in 0..slots {
        values[partial * slots + slot] = C::value_line(&acc, slot);
        if with_indices {
            indices[partial * slots + slot] = C::index_line(&acc, slot);
        }
    }
}

/// The partials of `column` the cube's planes staged in `values` and `indices`, `columns` a
/// plane, combined by the cube's first plane; every other unit is left with the identity.
#[cube]
fn merged_by_first_plane<Acc: Numeric, N: Size, C: Accumulable<Acc, N>>(
    values: &Shared<[Vector<Acc, N>]>,
    indices: &Shared<[Vector<u32, N>]>,
    column: usize,
    #[comptime] columns: usize,
    #[comptime] planes: usize,
    #[comptime] item: ReduceWorkItem,
) -> C {
    let mut total = C::identity(item.operation.monoid());
    if PLANE_POS == 0 {
        total = merged_partials::<Acc, N, C>(values, indices, column, columns, planes, item);
    }
    total
}

/// The partials of `column` the cube's planes staged in `values` and `indices`, `columns` a
/// plane, combined. A carrier of one slot unrolls its loop over the planes; a top-k's stays a
/// loop, as each of its partials is itself `k` lines.
#[cube]
fn merged_partials<Acc: Numeric, N: Size, C: Accumulable<Acc, N>>(
    values: &Shared<[Vector<Acc, N>]>,
    indices: &Shared<[Vector<u32, N>]>,
    column: usize,
    #[comptime] columns: usize,
    #[comptime] planes: usize,
    #[comptime] item: ReduceWorkItem,
) -> C {
    let operation = item.operation;
    let monoid = operation.monoid();
    let one_slot = operation.written_per_row() == 1;
    let mut total = C::identity(monoid);
    #[unroll(one_slot)]
    for plane in 0..planes {
        let partial = staged_partial::<Acc, N, C>(values, indices, plane * columns + column, item);
        total = C::combine(total, partial, monoid);
    }
    total
}

/// Partial `partial` of `values` and `indices` as [`stage_partial`] staged it.
#[cube]
fn staged_partial<Acc: Numeric, N: Size, C: Accumulable<Acc, N>>(
    values: &Shared<[Vector<Acc, N>]>,
    indices: &Shared<[Vector<u32, N>]>,
    partial: usize,
    #[comptime] item: ReduceWorkItem,
) -> C {
    let operation = item.operation;
    let slots = operation.written_per_row();
    let with_indices = operation.carrier().carries_indices();
    let mut staged = C::identity(operation.monoid());
    #[unroll]
    for slot in 0..slots {
        let index = match with_indices {
            true => indices[partial * slots + slot],
            false => Vector::new(0u32),
        };
        C::set_line(&mut staged, slot, values[partial * slots + slot], index);
    }
    staged
}

#[cfg(test)]
mod tests {
    use crate::reduce::testing::{
        CubeStridedMicrokernelLauncher, CubeStridedOverhangMicrokernelLauncher,
    };

    /// The cube's read into a carrier, rows 300 values long along the reduced dimension, four values a
    /// line.
    mod strided_along_300_long_four_wide {
        use super::*;
        every_operation!(CubeStridedMicrokernelLauncher::new(4), Along, 300, 4);
    }

    /// The same across the reduced dimension, each lane its own row.
    mod strided_across_300_long_four_wide {
        use super::*;
        every_operation!(CubeStridedMicrokernelLauncher::new(4), Across, 300, 4);
    }

    /// Rows 10 values long along the reduced dimension, a value a line, laid in three parts and
    /// read as one window: the window runs past the row's end.
    mod along_an_overhanging_window {
        use super::*;

        const MICROKERNEL: CubeStridedOverhangMicrokernelLauncher =
            CubeStridedOverhangMicrokernelLauncher::new(4, 3);

        every_operation!(MICROKERNEL, Along, 10, 1);

        /// Rows 2 values long, shorter than a top 3, the window a value past them: the slot no
        /// value fills keeps the identity's index.
        mod shorter_than_k {
            use super::*;
            reduce_tests!(MICROKERNEL, Along, 2, 1, Plain, [
                top_3: ReduceOperation::TopK { k: 3 },
                arg_top_3: ReduceOperation::ArgTopK { k: 3 },
            ]);
        }
    }

    /// Rows 10 values long across the reduced dimension, each lane its own row, laid in three
    /// parts and read as one window.
    mod across_an_overhanging_window {
        use super::*;

        const MICROKERNEL: CubeStridedOverhangMicrokernelLauncher =
            CubeStridedOverhangMicrokernelLauncher::new(4, 3);

        every_operation!(MICROKERNEL, Across, 10, 4);
    }
}
