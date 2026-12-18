use crate::reduce::accumulator::{accumulate_read, row_value_count};
use crate::reduce::write::UnitCarrierWriteMicrokernel;
use crate::reduce::{Accumulable, ReduceOperand, ReduceWorkItem};
use cubecl::tile::Tile;
use cubecl::tile::launch::Vectorization;
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};
use cubek_std::Hardware;
use cubek_std::microkernel::{CubePlanes, KernelEstimate, Microkernel};

/// A row reduced by one unit alone: it reads every line of the row and accumulates each as it lands.
/// Across rows, its lines hold a row a lane, so one unit reduces `width` rows at once.
///
/// It asks nothing of the plane, so it runs on every device.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UnitDirectReduceMicrokernel {
    #[cube(comptime)]
    item: ReduceWorkItem,
}

impl UnitDirectReduceMicrokernel {
    /// The work item this microkernel reduces.
    pub const fn item(&self) -> ReduceWorkItem {
        self.item
    }
}

#[cube]
impl UnitDirectReduceMicrokernel {
    /// One unit's rows of `input` reduced into `out` and `indices`.
    ///
    /// # Assumptions
    ///
    /// - Those of [`ReduceWorkItem`](crate::reduce::ReduceWorkItem), of its item.
    /// - `input` is the unit's whole rows: its lines stop at the rows' end.
    ///
    /// # Guarantees
    ///
    /// - Each row's result is in its cells of `out` (`k` for a top-k), and its indices in
    ///   `indices` where the item writes both.
    /// - It issues no barrier.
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
        input: &Tile,
        out: &mut Tile,
        indices: &ComptimeOption<Tile>,
    ) {
        unit_direct_reduce_microkernel::<In, Acc, Out, Idx, N, C>(input, out, indices, self.item)
    }
}

/// A unit's microkernel settles nothing by measurement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UnitDirectReduceMicrokernelSettings;

impl core::fmt::Display for UnitDirectReduceMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "default")
    }
}

impl core::fmt::Display for UnitDirectReduceMicrokernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{:?} {:?}", self.item.operation, self.item.lines_along)
    }
}

impl Microkernel for UnitDirectReduceMicrokernel {
    type WorkItem = ReduceWorkItem;
    type Settings = UnitDirectReduceMicrokernelSettings;
    type Operand = ReduceOperand;
    type CubeSpace = ();

    const DECLINE: &'static str = "the unit reduce runs on every device";

    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        vec![UnitDirectReduceMicrokernelSettings]
    }

    fn candidates(
        _hw: &Hardware,
        item: &ReduceWorkItem,
        _settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        core::iter::once(Self { item: *item })
    }

    /// # Panics
    ///
    /// Where its item writes what its operation does not allow
    /// ([`ReduceWorkItem::requirement`]).
    fn vectorize(&self, _: &(), vectorization: &mut Vectorization<ReduceOperand>) {
        vectorization.require(self.item.requirement());
    }

    /// A lower bound: the registers it keeps live.
    fn estimate(
        &self,
        _item: &ReduceWorkItem,
        _: &(),
        _planes: CubePlanes,
        estimate: &mut KernelEstimate,
    ) {
        estimate.work = Some(self.item.unit_work());
    }
}

#[cfg(test)]
impl UnitDirectReduceMicrokernel {
    /// The microkernel of `item`, as its one candidate is: what the component tests launch.
    pub(crate) fn from_item(item: ReduceWorkItem) -> Self {
        Self { item }
    }
}

/// One unit's row: every line of `input`, the unit's window of the rows it reduces, read in
/// `In`, mapped and accumulated in `Acc` into its carrier, and the total written to `out`, its window of the
/// output, in `Out`.
#[cube]
fn unit_direct_reduce_microkernel<
    In: Numeric,
    Acc: Numeric,
    Out: Numeric,
    Idx: Numeric,
    N: Size,
    C: Accumulable<Acc, N>,
>(
    input: &Tile,
    out: &mut Tile,
    indices: &ComptimeOption<Tile>,
    #[comptime] item: ReduceWorkItem,
) {
    let monoid = item.operation.monoid();
    let lines = input.flat::<In, N>();
    let count = lines.shape();
    let values = row_value_count::<N>(count, item);

    let first_line = 0usize;
    let mut acc = C::identity(monoid);
    for line in 0..count {
        accumulate_read::<In, Acc, N, C>(
            &mut acc,
            lines.read(line),
            first_line,
            line,
            values,
            item,
        );
    }

    comptime!(UnitCarrierWriteMicrokernel::from_item(item))
        .runtime()
        .write::<Out, Idx, Acc, N, C>(acc, out, indices, values);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reduce::ReduceOperation;
    use crate::reduce::testing::UnitDirectMicrokernelLauncher;
    use cubek_std::devices;

    #[test]
    fn it_runs_on_a_device_lacking_every_feature() {
        let hw = devices::lacking_every_feature(devices::m2_pro());
        let settings = UnitDirectReduceMicrokernel::settings(&hw)[0];
        let item = ReduceWorkItem::along_f32(ReduceOperation::Sum);
        assert!(UnitDirectReduceMicrokernel::best(&hw, &item, &settings).is_ok());
    }

    fn sum() -> UnitDirectReduceMicrokernel {
        UnitDirectReduceMicrokernel::from_item(ReduceWorkItem::along_f32(ReduceOperation::Sum))
    }

    #[test]
    fn along_the_row_the_output_is_written_a_cell_at_a_time() {
        let mut vectorization = Vectorization::new();
        sum().vectorize(&(), &mut vectorization);
        assert_eq!(vectorization.width(ReduceOperand::Out, |_| 8), 1);
    }

    estimates_its_items_work!(sum());

    #[test]
    fn it_displays_what_it_compiles() {
        assert_eq!(sum().to_string(), "Sum Dimension(1)");
    }

    /// The unit's rows 37 values long along the reduced dimension, a value a line.
    mod along_37_long_one_wide {
        use super::*;
        every_operation!(UnitDirectMicrokernelLauncher, Along, 37, 1);
    }

    /// Rows 64 values long along the reduced dimension, four values a line.
    mod along_64_long_four_wide {
        use super::*;
        every_operation!(UnitDirectMicrokernelLauncher, Along, 64, 4);
    }

    /// The unit's rows 37 values long across the reduced dimension, a row a line.
    mod across_37_long_one_wide {
        use super::*;
        every_operation!(UnitDirectMicrokernelLauncher, Across, 37, 1);
    }

    /// The unit's rows 300 values long across the reduced dimension, each lane its own row.
    mod across_300_long_four_wide {
        use super::*;
        every_operation!(UnitDirectMicrokernelLauncher, Across, 300, 4);
    }

    /// The unit's edge rows, 64 values long along the reduced dimension, four values a line.
    mod edges_along {
        use super::*;
        edge_rows!(UnitDirectMicrokernelLauncher, Along, 64, 4);
    }

    /// The unit's edge rows, 300 values long across the reduced dimension, each lane its own row.
    mod edges_across {
        use super::*;
        edge_rows!(UnitDirectMicrokernelLauncher, Across, 300, 4);
    }

    #[test]
    fn its_settings_display_as_the_default() {
        assert_eq!(UnitDirectReduceMicrokernelSettings.to_string(), "default");
    }
}
