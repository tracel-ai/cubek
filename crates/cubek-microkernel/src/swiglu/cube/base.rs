use super::CubeSwigluMicrokernelSettings;
use super::microkernel::cube_swiglu_microkernel;
use crate::row_store::CubeStage;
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
///   divides the run, a unit's share walked in a loop past
///   [`MAX_UNROLLED_LINES`](CubeSwigluMicrokernelSettings::MAX_UNROLLED_LINES).
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeSwigluMicrokernel {
    #[cube(comptime)]
    run: usize,
    #[cube(comptime)]
    units: usize,
}

impl CubeSwigluMicrokernel {
    /// Elements of the row one run spans.
    pub fn run(&self) -> usize {
        self.run
    }

    /// Units sharing a run.
    pub fn units(&self) -> usize {
        self.units
    }
}

#[cube]
impl CubeSwigluMicrokernel {
    /// `out = silu(gate) ⊙ up` over the cube's runs: `input` windowed to the cube's box, both
    /// halves of it, `out` the cube's window of the output, which its groups write through one
    /// store, straight or staged and encoded as `stage` says, its lines `N` elements of `E` wide.
    /// `cube` is the cube's Region, which it walks group by group.
    ///
    /// The Scope Instance is one cube: every unit reads its lines of both halves of `input` and
    /// writes them into `out`, its units sharing nothing. It issues no barrier but under an
    /// encoded stage, two.
    pub fn swiglu<E: Float, N: Size>(
        &self,
        cube: &Region,
        input: &Tile,
        out: &Tile,
        #[comptime] stage: CubeStage,
    ) {
        cube_swiglu_microkernel::<E, N>(
            cube,
            input,
            out,
            self.run,
            self.units,
            CubeSwigluMicrokernelSettings::MAX_UNROLLED_LINES,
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

    const DECLINE: &'static str = "the cube's runs ask nothing of the hardware";

    /// The default, then the same group a line each, then groups of 64 units: of a line each,
    /// which spreads a decode step's single row over the most cubes, and of more lines, what a
    /// prompt's many rows want.
    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        vec![
            Self::Settings::DEFAULT,
            Self::Settings::ONE_LINE,
            Self::Settings::SPREAD,
            Self::Settings::SHORT_RUNS,
            Self::Settings::LONG_RUNS,
        ]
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
        let power_below = |count: usize| 1usize << count.max(1).ilog2();
        let (width, row_lines) = (item.width, item.lines());
        let units = power_below(settings.units.get()).min(power_below(
            hw.properties.hardware.max_units_per_cube as usize,
        ));
        let lines = settings.lines.get().min(Self::Settings::MAX_UNROLLED_LINES);
        let divisor = (1..=(units * lines).min(row_lines))
            .rev()
            .find(|&run| {
                row_lines.is_multiple_of(run)
                    && item.store.holds_cube_run(run * width, row_lines * width)
            })
            .unwrap_or(row_lines);
        let run_lines = match divisor < units.min(row_lines) {
            true => row_lines,
            false => divisor,
        };
        core::iter::once(Self {
            run: run_lines * width,
            units: units.min(power_below(run_lines)),
        })
    }

    /// Every operand along its run ([`SwigluOperand::require_along_run`]).
    fn vectorize(&self, _: &(), vectorization: &mut Vectorization<SwigluOperand>) {
        SwigluOperand::require_along_run(self.run, vectorization);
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
        estimate.work = Some(unit_work(item.width, item.element));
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
