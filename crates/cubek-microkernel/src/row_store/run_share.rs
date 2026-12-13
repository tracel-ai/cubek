#[cfg(feature = "rms-norm")]
use cubecl::ir::ElemType;
use cubecl::{self as cubecl, cube, prelude::*};
#[cfg(feature = "rms-norm")]
use cubek_std::microkernel::{ArithmeticInstruction, UnitWork};

/// How an owner's units share the run of a row they hold: `elements` of the tile, in lines of the
/// width the tile binds at, each of `units` units taking every `units`-th line, so consecutive
/// units read consecutive lines.
///
/// # Assumptions
///
/// - `units` is at least one, and every width it is asked at is at least one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RunShare {
    /// Elements of the run the owner holds, whole lines at every width the tile binds at.
    pub elements: usize,
    /// Units sharing them.
    pub units: usize,
}

impl RunShare {
    /// The most lines one unit's walk of its share unrolls: past it the registers, not the row,
    /// bound the kernel, an unrolled walk takes longer to compile than the launch it serves takes
    /// to run, and the share is walked in a loop.
    pub const MAX_UNROLLED_LINES: usize = 16;

    /// Lines of `elements` at `lane_count` elements a line.
    pub fn lines_of(elements: usize, lane_count: usize) -> usize {
        elements.div_ceil(lane_count)
    }

    /// The largest power of two at most `count`, one where `count` is zero: a group of units a
    /// target or a bound of `count` allows.
    pub fn units_within(count: usize) -> usize {
        1usize << count.max(1).ilog2()
    }

    /// Lines of the run at `lane_count` elements a line.
    pub fn lines_at_width(&self, lane_count: usize) -> usize {
        Self::lines_of(self.elements, lane_count)
    }

    /// Lines one unit holds at `lane_count` elements a line: every `units`-th of the run, the
    /// last unit's share one short where the units do not divide it.
    pub fn per_unit_at_width(&self, lane_count: usize) -> usize {
        self.lines_at_width(lane_count).div_ceil(self.units)
    }

    /// Whether a unit's walk at `lane_count` elements a line unrolls: its share is at most
    /// [`MAX_UNROLLED_LINES`](Self::MAX_UNROLLED_LINES).
    pub fn unrolled_at_width(&self, lane_count: usize) -> bool {
        self.per_unit_at_width(lane_count) <= Self::MAX_UNROLLED_LINES
    }

    /// What one unit holds when it keeps its whole share in registers beside a partial, its lines
    /// `lane_count` elements of `element` wide: a lower bound counting what it keeps live and not
    /// what the compiler adds, squared with the device's vector arithmetic.
    #[cfg(feature = "rms-norm")]
    pub fn held_work_at_width(&self, lane_count: usize, element: ElemType) -> UnitWork {
        let bytes = self.per_unit_at_width(lane_count) * lane_count * element.size();
        UnitWork {
            instruction: ArithmeticInstruction::Vector,
            registers: bytes.div_ceil(size_of::<u32>()) as u32 + 1,
        }
    }
}

/// Whether line `line` of a unit's walk of `share`, its lines `N` elements wide, lies in the run:
/// every line does where the units divide the run's lines, and otherwise those before its end.
#[cube]
pub fn run_holds_line<N: Size>(line: usize, #[comptime] share: RunShare) -> bool {
    let width = N::value();
    let lines = comptime!(share.lines_at_width(width));
    lines.is_multiple_of(share.units) || line < lines
}
