use crate::reduce::cube::{
    CubePartialReduceMicrokernel, CubeStagedReduceMicrokernel, CubeStagedReduceMicrokernelSettings,
    CubeStridedReduceMicrokernel,
};
use crate::reduce::read::UnitPartialsReduceMicrokernel;
use crate::reduce::{Accumulable, ReduceOperand, ReduceWorkItem};
use cubecl::tile::Tile;
use cubecl::tile::launch::{Decline, Vectorization};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};
use cubek_std::Hardware;
use cubek_std::microkernel::{CubePlanes, KernelEstimate, Microkernel};

/// Bytes of the slot of shared memory a cube's first unit hands it its arrival through.
const ARRIVAL_SLOT_BYTES: usize = size_of::<u32>();

/// A row split across cubes, each reducing its part with the cube's strided read, then storing its
/// partial apart: the last of the row's cubes to finish merges the partials and writes the row.
///
/// It runs where the cube's microkernel runs and where one cube's stores reach another within a
/// launch (`device_memory_scope`), which is how the cubes meet: on WGSL, whose storage barrier
/// orders a workgroup's own memory only, the last cube was seen reading another's partial as the
/// zero it stored before the write.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HypercubeLastArrivalReduceMicrokernel {
    /// The cube read each cube reduces its part with.
    #[cube(comptime)]
    part: CubeStridedReduceMicrokernel,
}

impl HypercubeLastArrivalReduceMicrokernel {
    /// The read each cube reduces its part with.
    ///
    /// # Guarantees
    ///
    /// - The part it was built with, whose plane width and count its cubes run at.
    pub fn part(&self) -> CubeStridedReduceMicrokernel {
        self.part
    }

    /// The item its cubes reduce.
    ///
    /// # Guarantees
    ///
    /// - Its part's item, the one its cubes read and its kernel counts a line's row lanes from.
    pub fn item(&self) -> ReduceWorkItem {
        self.part.item()
    }
}

#[cube]
impl HypercubeLastArrivalReduceMicrokernel {
    /// One cube's part of a row of `input`, the row's last cube writing it to `out` and `indices`.
    ///
    /// # Assumptions
    ///
    /// - Those of [`ReduceWorkItem`](crate::reduce::ReduceWorkItem), of its item.
    /// - The cube that runs it holds its [`part`](Self::part)'s planes, each as wide as the plane
    ///   the device commits to, the width [`best`](Microkernel::best) built it at.
    /// - `arrivals[counter]` holds zero when the launch starts, and exactly `parts` cubes of the
    ///   launch count themselves in at it, each once, each with its own `part` below `parts`.
    /// - No other row's cubes write the slots of `partials` and `partial_indices` this row's
    ///   cubes store their partials in.
    /// - `values` is the row's length; past it, `input` reads the edge monoid's identity.
    /// - Its shared memory at the launch's width
    ///   ([`shared_memory_bytes_at_lane_count`](Self::shared_memory_bytes_at_lane_count)) fits the
    ///   device's budget.
    ///
    /// # Guarantees
    ///
    /// - The row's last cube to arrive writes the row's result to its cells of `out` (`k` for a
    ///   top-k), and its indices to `indices` where the item writes both.
    /// - The launch leaves `arrivals[counter]` at zero, so its caller's counters serve the next
    ///   launch.
    /// - Its cube barriers span the cube, every unit of which reaches them; its storage barriers
    ///   order the cube's stores before its arrival, and the last cube's loads after every arrival.
    ///
    /// # Panics
    ///
    /// When the kernel compiles, where the item breaks
    /// [`ReduceWorkItem`](crate::reduce::ReduceWorkItem)'s Assumptions on `indices` (a tile handed
    /// where the item writes no indices, none where it writes them, or writes its operation does
    /// not allow) or on `partial_indices` (a tile handed where its carrier keeps no
    /// indices, or none where it keeps them).
    #[allow(
        clippy::too_many_arguments,
        reason = "the operands and the cube's place in its row, as the microkernel takes them"
    )]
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
        partials: &mut Tile,
        partial_indices: &ComptimeOption<Tile>,
        arrivals: &[Atomic<u32>],
        counter: usize,
        part: usize,
        parts: usize,
        first_line: usize,
        values: usize,
    ) {
        hypercube_last_arrival_reduce_microkernel::<In, Acc, Out, Idx, N, C>(
            input,
            out,
            indices,
            partials,
            partial_indices,
            arrivals,
            counter,
            part,
            parts,
            first_line,
            values,
            self.part,
        )
    }
}

impl HypercubeLastArrivalReduceMicrokernel {
    /// Bytes of shared memory each cube allocates with its lines `width` lanes wide: its part's,
    /// and the slot its first unit hands the cube its arrival through.
    pub fn shared_memory_bytes_at_lane_count(&self, width: usize) -> usize {
        self.part.shared_memory_bytes_at_lane_count(width) + ARRIVAL_SLOT_BYTES
    }
}

impl core::fmt::Display for HypercubeLastArrivalReduceMicrokernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}", self.part)
    }
}

#[cfg(test)]
impl HypercubeLastArrivalReduceMicrokernel {
    /// The microkernel whose cubes reduce their part with `part`: what the component tests launch.
    pub(crate) fn from_part(part: CubeStridedReduceMicrokernel) -> Self {
        Self { part }
    }
}

/// Whether one cube's stores reach another within a launch on `hw`, which is how the cubes meet.
fn meets_in_device_memory(hw: &Hardware) -> bool {
    hw.properties.features.device_memory_scope
}

impl Microkernel for HypercubeLastArrivalReduceMicrokernel {
    type WorkItem = ReduceWorkItem;
    type Settings = CubeStagedReduceMicrokernelSettings;
    type Operand = ReduceOperand;
    type CubeSpace = ();

    const DECLINE: &'static str = "the last-arrival hypercube needs one cube's stores reaching \
        another within a launch (`device_memory_scope`)";

    /// The cube microkernel's.
    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        CubeStagedReduceMicrokernel::settings(hw)
    }

    fn candidates(
        hw: &Hardware,
        item: &ReduceWorkItem,
        settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        let meets = meets_in_device_memory(hw);
        CubeStagedReduceMicrokernel::candidates(hw, item, settings)
            .filter(move |_| meets)
            .map(|cube| Self {
                part: cube.as_strided(),
            })
    }

    /// The hypercube of the cube's best where the cubes meet in device memory, the cube's own
    /// Decline coming through where the device runs no cube.
    fn best(
        hw: &Hardware,
        item: &ReduceWorkItem,
        settings: &Self::Settings,
    ) -> Result<Self, Decline> {
        let part = CubeStagedReduceMicrokernel::best(hw, item, settings)?;
        if !meets_in_device_memory(hw) {
            return Err(Decline::Unserved { why: Self::DECLINE });
        }
        Ok(Self {
            part: part.as_strided(),
        })
    }

    /// # Panics
    ///
    /// Where its item writes what its operation does not allow
    /// ([`ReduceWorkItem::requirement`]).
    fn vectorize(&self, _: &(), vectorization: &mut Vectorization<ReduceOperand>) {
        vectorization.require(self.part.item().requirement());
    }

    /// The merging unit holds the merged carrier and one partial, beside two registers of its own:
    /// a lower bound, above what a unit of its part's read holds.
    fn estimate(
        &self,
        _item: &ReduceWorkItem,
        _: &(),
        _planes: CubePlanes,
        estimate: &mut KernelEstimate,
    ) {
        estimate.work = Some(self.part.item().merge_work());
    }
}

/// One cube's part of a row its `parts` cubes split: the cube reduces `input`, its window of the
/// part, with the cube's strided read, each line indexed `first_line` lines further, its place in
/// the whole row; a part the row's end cuts short reads the edge monoid's identity past it. Its first unit
/// stores the partial as partial `part` of the row's `partials` and `partial_indices`, its
/// carrier's lines a slot apart, and the cube counts itself in at the row's `counter` of
/// `arrivals`. The row's last cube to count merges every partial and writes the
/// row to `out`, and to `indices` where both halves are written, as the cube's microkernel writes
/// a row, a mean dividing by `values`, the values the whole row holds.
///
/// The cube meets on `sync_storage` before it counts, so its partial lands first, and again before
/// the last cube reads the others'.
#[cube]
fn hypercube_last_arrival_reduce_microkernel<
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
    partials: &mut Tile,
    partial_indices: &ComptimeOption<Tile>,
    arrivals: &[Atomic<u32>],
    counter: usize,
    part: usize,
    parts: usize,
    first_line: usize,
    values: usize,
    #[comptime] cube: CubeStridedReduceMicrokernel,
) {
    comptime!(CubePartialReduceMicrokernel::from_strided(cube))
        .runtime()
        .reduce::<In, Acc, N, C>(input, partials, partial_indices, part, first_line, values);

    // The partial lands at device scope before the cube counts itself in.
    sync_storage();
    let last = counts_in_last(arrivals, counter, parts);
    sync_storage_where_last(last);

    let merges = last && UNIT_POS == 0;
    if merges {
        comptime!(UnitPartialsReduceMicrokernel::from_item(cube.item()))
            .runtime()
            .reduce::<Out, Idx, Acc, N, C>(
                &*partials,
                partial_indices,
                parts,
                out,
                indices,
                values,
            );
    }
    reset_count_where(arrivals, counter, merges);
}

/// Whether the cube is the last of its row's `parts` to count itself in at `counter` of `arrivals`:
/// its first unit counts it in, and the cube meets so every unit answers the same.
#[cube]
fn counts_in_last(arrivals: &[Atomic<u32>], counter: usize, parts: usize) -> bool {
    let mut arrived = Shared::<[u32]>::new_slice(1usize);
    if UNIT_POS == 0 {
        arrived[0] = arrivals[counter].fetch_add(1u32);
    }

    sync_cube();
    arrived[0] as usize + 1 == parts
}

/// What every other cube of the row stored acquired before it is read, by the cube whose units all
/// hold `last`.
#[cube]
fn sync_storage_where_last(last: bool) {
    if last {
        sync_storage();
    }
}

/// The counter at `counter` of `arrivals` set back to zero by the unit that `merges` the row, which
/// every other cube of the row counted in before: nothing counts there again in this launch.
#[cube]
fn reset_count_where(arrivals: &[Atomic<u32>], counter: usize, merges: bool) {
    if merges {
        arrivals[counter].store(0u32);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reduce::testing::{HypercubeLastArrivalMicrokernelLauncher, empty_estimate};
    use crate::reduce::{ReduceOperation, ReduceWorkItem};
    use cubek_std::devices;

    /// A hypercube's cube holds its part's shared memory and one arrival slot beside it.
    #[test]
    fn a_cube_holds_its_parts_memory_and_an_arrival_slot() {
        const LANE_COUNT: usize = 32;
        const PLANE_COUNT: usize = 4;
        const LINE_LANE_COUNT: usize = 4;
        let item = ReduceWorkItem::along_f32(ReduceOperation::Sum);
        let part = CubeStridedReduceMicrokernel::new(item, LANE_COUNT, PLANE_COUNT);
        let hypercube = HypercubeLastArrivalReduceMicrokernel::from_part(part);
        assert_eq!(
            hypercube.shared_memory_bytes_at_lane_count(LINE_LANE_COUNT),
            part.shared_memory_bytes_at_lane_count(LINE_LANE_COUNT) + size_of::<u32>()
        );
    }

    /// Its cubes meet through device memory, so without device memory scope it has no candidate.
    #[test]
    fn it_needs_device_memory_scope() {
        let mut hw = devices::m2_pro();
        devices::features(&mut hw).device_memory_scope = false;
        let item = ReduceWorkItem::along_f32(ReduceOperation::Sum);
        let settings = HypercubeLastArrivalReduceMicrokernel::settings(&hw)[0];
        assert_eq!(
            HypercubeLastArrivalReduceMicrokernel::best(&hw, &item, &settings),
            Err(Decline::Unserved {
                why: HypercubeLastArrivalReduceMicrokernel::DECLINE
            })
        );
    }

    /// The cube's own Decline comes through: a range of plane widths.
    #[test]
    fn it_declines_where_its_cube_declines() {
        let hw = devices::rdna_range();
        let settings = HypercubeLastArrivalReduceMicrokernel::settings(&hw)[0];
        let item = ReduceWorkItem::along_f32(ReduceOperation::Sum);
        let declined = HypercubeLastArrivalReduceMicrokernel::best(&hw, &item, &settings);
        assert!(
            matches!(declined, Err(Decline::ImprecisePlaneDim { .. })),
            "{declined:?}"
        );
    }

    /// The merged carrier and one partial, a line each, beside two registers.
    #[test]
    fn its_estimate_counts_the_merged_carrier_and_a_partial() {
        let item = ReduceWorkItem::along_f32(ReduceOperation::Sum);
        let part = CubeStridedReduceMicrokernel::new(item, 32, 4);
        let planes = CubePlanes {
            count: 4,
            width: 32,
        };
        let mut estimate = empty_estimate();
        HypercubeLastArrivalReduceMicrokernel::from_part(part).estimate(
            &item,
            &(),
            planes,
            &mut estimate,
        );
        assert_eq!(estimate.work.map(|work| work.registers), Some(4));
    }

    /// Rows 10 values long along the reduced dimension, a value a line, in three parts: the row's end
    /// cuts the last part short.
    mod along_an_overhanging_part {
        use super::*;

        const MICROKERNEL: HypercubeLastArrivalMicrokernelLauncher =
            HypercubeLastArrivalMicrokernelLauncher::new(4, 3);

        every_operation!(MICROKERNEL, Along, 10, 1);

        /// Rows 2 values long, shorter than a top 3: the last part lies wholly past the row's end,
        /// and the slots no value fills keep the identity.
        mod shorter_than_k {
            use super::*;
            reduce_tests!(MICROKERNEL, Along, 2, 1, Plain, [
                top_3: ReduceOperation::TopK { k: 3 },
                arg_top_3: ReduceOperation::ArgTopK { k: 3 },
            ]);
        }
    }

    /// Rows 10 values long across the reduced dimension, each lane its own row, in three parts: the
    /// row's end cuts the last part short.
    mod across_an_overhanging_part {
        use super::*;

        const MICROKERNEL: HypercubeLastArrivalMicrokernelLauncher =
            HypercubeLastArrivalMicrokernelLauncher::new(4, 3);

        every_operation!(MICROKERNEL, Across, 10, 4);
    }

    /// Rows 64 values long along the reduced dimension, a value a line, in two parts each shorter than
    /// a cube's units.
    mod along_two_short_parts {
        use super::*;

        const MICROKERNEL: HypercubeLastArrivalMicrokernelLauncher =
            HypercubeLastArrivalMicrokernelLauncher::new(4, 2);

        every_operation!(MICROKERNEL, Along, 64, 1);
    }

    /// Rows 8192 values long along the reduced dimension, four values a line, in eight parts each
    /// several times a cube's units.
    mod along_eight_long_parts {
        use super::*;

        const MICROKERNEL: HypercubeLastArrivalMicrokernelLauncher =
            HypercubeLastArrivalMicrokernelLauncher::new(4, 8);

        every_operation!(MICROKERNEL, Along, 8192, 4);

        /// The edge rows, in the same eight parts.
        mod edges {
            use super::*;
            edge_rows!(MICROKERNEL, Along, 8192, 4);
        }
    }

    /// Rows 300 values long across the reduced dimension, each lane its own row, in three parts.
    mod across_three_parts {
        use super::*;

        const MICROKERNEL: HypercubeLastArrivalMicrokernelLauncher =
            HypercubeLastArrivalMicrokernelLauncher::new(4, 3);

        every_operation!(MICROKERNEL, Across, 300, 4);

        /// The edge rows, in the same three parts.
        mod edges {
            use super::*;
            edge_rows!(MICROKERNEL, Across, 300, 4);
        }
    }

    /// What its part's cube asks of the operands.
    #[test]
    fn along_the_row_its_output_takes_a_cell_a_row() {
        let (lanes, planes) = (32, 4);
        let item = ReduceWorkItem::along_f32(ReduceOperation::Sum);
        let part = CubeStridedReduceMicrokernel::new(item, lanes, planes);
        let mut vectorization = Vectorization::new();
        HypercubeLastArrivalReduceMicrokernel::from_part(part).vectorize(&(), &mut vectorization);
        assert_eq!(vectorization.width(ReduceOperand::Out, |_| 8), 1);
    }

    #[test]
    fn it_displays_its_part() {
        let (lanes, planes) = (32, 4);
        let item = ReduceWorkItem::along_f32(ReduceOperation::Sum);
        let part = CubeStridedReduceMicrokernel::new(item, lanes, planes);
        let hypercube = HypercubeLastArrivalReduceMicrokernel::from_part(part);
        assert_eq!(hypercube.to_string(), part.to_string());
    }
}
