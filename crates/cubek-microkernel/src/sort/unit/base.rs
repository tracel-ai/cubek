use super::microkernel::unit_sort_microkernel;
use super::settings::UnitSortMicrokernelSettings;
use crate::sort::SortWorkItem;
use cubecl::tile::Tile;
use cubecl::tile::launch::Vectorization;
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};
use cubek_std::Hardware;
use cubek_std::microkernel::{
    ArithmeticInstruction, CubePlanes, KernelEstimate, Microkernel, UnitWork,
};

/// One row sorted by one unit alone, in place in its window of the outputs.
///
/// Every device runs it: it asks nothing of the plane.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UnitSortMicrokernel {
    #[cube(comptime)]
    item: SortWorkItem,
}

#[cube]
impl UnitSortMicrokernel {
    /// `input`, one unit's row, sorted into `values` and, where the item writes them, its
    /// positions into `indices`, in the order of [`sorts_before`](crate::sort::sorts_before).
    ///
    /// # Assumptions
    ///
    /// - `input`, `values` and `indices` are this unit's whole row, read and written by no other
    ///   unit, `input` in `E` and `indices` in `I`.
    ///
    /// # Guarantees
    ///
    /// - It writes every position of the row in `values`, and in `indices` where handed, and none
    ///   past it; it issues no barrier.
    ///
    /// # Panics
    ///
    /// At expansion, where `indices` is handed and the item writes no indices, or the reverse.
    pub fn sort<E: Numeric, I: Numeric>(
        &self,
        input: &Tile,
        values: &mut Tile,
        indices: &ComptimeOption<Tile>,
    ) {
        unit_sort_microkernel::<E, I>(input, values, indices, comptime!(self.item))
    }
}

impl Microkernel for UnitSortMicrokernel {
    type WorkItem = SortWorkItem;
    type Settings = UnitSortMicrokernelSettings;
    type Operand = ();
    type CubeSpace = ();

    const DECLINE: &'static str = "the unit sort runs on every device";

    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        vec![UnitSortMicrokernelSettings]
    }

    fn candidates(
        _hw: &Hardware,
        item: &SortWorkItem,
        _settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        core::iter::once(Self { item: *item })
    }

    // Width 1: vector loads pay off only where a bench shows the sort bound by its loads.
    fn vectorize(&self, _: &(), _vectorization: &mut Vectorization<()>) {}

    /// A lower bound: the two keys and two indices a compare-exchange holds.
    fn estimate(
        &self,
        _item: &SortWorkItem,
        _: &(),
        _planes: CubePlanes,
        estimate: &mut KernelEstimate,
    ) {
        estimate.work = Some(UnitWork {
            instruction: ArithmeticInstruction::Vector,
            registers: 4,
        });
    }
}
