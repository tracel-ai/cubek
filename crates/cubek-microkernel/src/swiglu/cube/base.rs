use super::CubeSwigluMicrokernelSettings;
use super::microkernel::cube_swiglu_microkernel;
use crate::row_store::{CubeStage, RunShare};
use crate::swiglu::{SwigluOperand, SwigluWorkItem};
use cubecl::ir::ElemType;
use cubecl::tile::launch::Vectorization;
use cubecl::tile::{Region, Tile};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};
use cubek_std::Hardware;
use cubek_std::microkernel::{
    ArithmeticInstruction, CubePlanes, KernelEstimate, Microkernel, UnitWork,
};

/// A cube's runs, one row's run each, dealt across a group of its units: unit `u` of a group takes
/// lines `u + i · units` of the run, so consecutive units read consecutive lines, and no unit waits
/// on another.
///
/// A run is whole lines of its row and divides it, so no tile overhangs the row: a tile that did
/// would be masked an element at a time. Under a plain store it asks nothing of the hardware (no
/// plane instruction, no width the device commits to), so it runs everywhere; a packed store's
/// encoding meets through planes ([`RowStore::runs_on`](crate::row_store::RowStore::runs_on)).
///
/// It holds what it derived, not the settings it derived it from: two settings that derive one
/// launch are one candidate, which a round compiles and times once. Its run and units are extents
/// the kernel compiles, as the width its routine's partitioning compiles in is: the units walk
/// their share of the run, and the autotune key holds the width exactly.
///
/// # Assumptions
///
/// - Its cube holds groups of [`units`](Self::units) units along `x`, one group a run, the groups
///   along `y`.
///
/// # Guarantees
///
/// - Its run is whole lines at its work item's width, and it runs at every narrower width that
///   divides the run, a unit's share past 16 lines walked in a loop.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeSwigluMicrokernel {
    #[cube(comptime)]
    run: usize,
    #[cube(comptime)]
    units: usize,
}

impl CubeSwigluMicrokernel {
    /// Elements of the row one run spans.
    ///
    /// # Guarantees
    ///
    /// - Whole lines at its work item's width, dividing the row, and a run the store lets a cube
    ///   encode. A row of no elements is planned as one line, so there the run is one line past
    ///   the row.
    pub fn run(&self) -> usize {
        self.run
    }

    /// Units sharing a run.
    ///
    /// # Guarantees
    ///
    /// - A power of two, at most a cube's units and the run's lines at its work item's width.
    pub fn units(&self) -> usize {
        self.units
    }
}

#[cube]
impl CubeSwigluMicrokernel {
    /// `out = silu(gate) ⊙ up` over the cube's runs: `input` windowed to the cube's box, both
    /// halves of it, `out` the cube's window of the output, which its groups write through one
    /// store, straight or staged and encoded as `stage` says, its elements `E`. `cube` is the
    /// cube's Region, which it walks group by group.
    ///
    /// The Scope Instance is one cube: every unit reads its lines of both halves of `input` and
    /// writes them into `out`, its units sharing nothing. It issues no barrier but under an
    /// encoded stage, two.
    ///
    /// # Assumptions
    ///
    /// - `out` binds at `input`'s width, and it divides the run.
    /// - Every unit of the cube calls it once, in uniform control flow.
    pub fn swiglu<E: Float>(
        &self,
        cube: &Region,
        input: &Tile,
        out: &Tile,
        #[comptime] stage: CubeStage,
    ) {
        let size!(N) = input.vector_size();
        cube_swiglu_microkernel::<E, N>(
            cube,
            input,
            out,
            comptime!(RunShare {
                elements: self.run,
                units: self.units
            }),
            stage,
        )
    }
}

/// Its run and its units.
impl core::fmt::Display for CubeSwigluMicrokernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "run={} units={}", self.run, self.units)
    }
}

impl Microkernel for CubeSwigluMicrokernel {
    type WorkItem = SwigluWorkItem;
    type Settings = CubeSwigluMicrokernelSettings;
    type Operand = SwigluOperand;
    type CubeSpace = ();

    const DECLINE: &'static str =
        "none: the cube's runs ask nothing of the device, so every device runs one";

    /// Each group a round times ([`TARGETS`](CubeSwigluMicrokernelSettings::TARGETS)).
    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        Self::Settings::TARGETS.into()
    }

    /// The group the settings target, a power of two no larger than a cube holds, and the longest
    /// run dividing the row that it holds at the lines the settings target, and that the store
    /// holds, or the whole row where no such run fills the group, a prime count of lines among
    /// them; the group shrinks to the run where the run is shorter. Every device runs it.
    fn candidates(
        hw: &Hardware,
        item: &SwigluWorkItem,
        settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        let (width, row_lines) = (item.lane_count, item.lines());
        let max_units = hw.properties.hardware.max_units_per_cube as usize;
        let units = RunShare::units_within(settings.units.get().min(max_units));
        let lines = settings.lines.get().min(RunShare::MAX_UNROLLED_LINES);
        let cube_step = item.store.cube_run_step_of_row(item.dim);
        let divisor = (1..=(units * lines).min(row_lines))
            .rev()
            .find(|&run| row_lines.is_multiple_of(run) && (run * width).is_multiple_of(cube_step))
            .unwrap_or(row_lines);
        let run_lines = match divisor < units.min(row_lines) {
            true => row_lines,
            false => divisor,
        };
        core::iter::once(Self {
            run: run_lines * width,
            units: units.min(RunShare::units_within(run_lines)),
        })
    }

    /// Every operand along its run ([`SwigluOperand::along_run`]).
    fn vectorize(&self, _: &(), vectorization: &mut Vectorization<SwigluOperand>) {
        for requirement in SwigluOperand::along_run(self.run) {
            vectorization.require(requirement);
        }
    }

    /// Each unit holds a line of either half at a time beside its result, at the item's width,
    /// computed with the device's vector arithmetic; the reads are its routine's to count.
    fn estimate(
        &self,
        item: &SwigluWorkItem,
        _: &(),
        _planes: CubePlanes,
        estimate: &mut KernelEstimate,
    ) {
        estimate.work = Some(unit_work(item.lane_count, item.element));
    }
}

/// What one unit holds at a time, lines `width` elements of `element` wide: a line of the gate,
/// one of the up and its result.
fn unit_work(width: usize, element: ElemType) -> UnitWork {
    let bytes = 3 * width * element.size();
    UnitWork {
        instruction: ArithmeticInstruction::Vector,
        registers: bytes.div_ceil(size_of::<u32>()) as u32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::row_store::RowStore;
    use core::num::NonZeroUsize;
    use cubecl::ir::FloatKind;
    use cubek_std::devices;

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);

    /// A run is the longest dividing the row that its group holds at the lines the settings
    /// target: 1024 lines of a row are one run of a 256-unit group, four lines a unit.
    #[test]
    fn a_run_is_the_longest_its_group_holds() {
        let item = SwigluWorkItem {
            element: F16,
            dim: 8192,
            store: RowStore::Plain,
            lane_count: 8,
        };
        let settings = CubeSwigluMicrokernelSettings::DEFAULT;
        let cube = CubeSwigluMicrokernel::best(&devices::strix_halo(), &item, &settings).unwrap();
        assert_eq!((cube.run(), cube.units()), (8192, 256));
    }

    /// A group shrinks to a run shorter than its units: 16 lines take 16 units.
    #[test]
    fn a_group_shrinks_to_a_short_run() {
        let item = SwigluWorkItem {
            element: F16,
            dim: 128,
            store: RowStore::Plain,
            lane_count: 8,
        };
        let settings = CubeSwigluMicrokernelSettings::DEFAULT;
        let cube = CubeSwigluMicrokernel::best(&devices::strix_halo(), &item, &settings).unwrap();
        assert_eq!((cube.run(), cube.units()), (128, 16));
    }

    /// A prime row longer than a group unrolls, no divisor of it filling the group, is one run,
    /// every unit walking more lines than it unrolls, rather than runs of a line in cubes of a
    /// unit.
    #[test]
    fn a_long_prime_row_is_one_run_walked_in_a_loop() {
        let item = SwigluWorkItem {
            element: F32,
            dim: 5003,
            store: RowStore::Plain,
            lane_count: 1,
        };
        let settings = CubeSwigluMicrokernelSettings::DEFAULT;
        let cube = CubeSwigluMicrokernel::best(&devices::strix_halo(), &item, &settings).unwrap();
        assert_eq!((cube.run(), cube.units()), (5003, 256));
        let share = RunShare {
            elements: cube.run(),
            units: cube.units(),
        };
        assert!(share.per_unit_at_width(1) > RunShare::MAX_UNROLLED_LINES);
    }

    /// Under a packed store a run is whole words of block scales: no run of at most 64 elements
    /// is a word of 128, so the row is one run.
    #[test]
    fn a_packed_run_is_whole_words_of_scales() {
        let store = RowStore::Packed {
            block: NonZeroUsize::new(32).unwrap(),
            scales_per_word: NonZeroUsize::new(4).unwrap(),
        };
        let item = SwigluWorkItem {
            element: F32,
            dim: 8192,
            store,
            lane_count: 1,
        };
        let settings = CubeSwigluMicrokernelSettings::SPREAD;
        let cube = CubeSwigluMicrokernel::best(&devices::strix_halo(), &item, &settings).unwrap();
        assert_eq!(cube.run(), 8192);
        assert!(
            cube.run()
                .is_multiple_of(store.cube_run_step_of_row(item.dim))
        );
    }
}
