use cubecl::{self as cubecl, cube, prelude::*};

/// How an owner's units share the run of a row they hold: `elements` of the tile, in lines of the
/// width the tile binds at, each of `units` units taking every `units`-th line, so consecutive
/// units read consecutive lines.
///
/// # Assumptions
///
/// - `units` is at least one, and every width it is asked at is at least one.
///
/// # Guarantees
///
/// - At every width, the units' shares cover the run's lines once each, and no two units' shares
///   differ by more than one line.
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

    /// The largest power of two at most `count`: a group of units a target or a bound of `count`
    /// allows.
    ///
    /// # Assumptions
    ///
    /// - `count` is at least one.
    ///
    /// # Panics
    ///
    /// Where `count` is zero, against its Assumption.
    pub fn units_within(count: usize) -> usize {
        1usize << count.ilog2()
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
}

/// Whether line `line` of a unit's walk of `share`, its lines `N` elements wide, lies in the run:
/// every line does where the units divide the run's lines, and otherwise those before its end.
///
/// # Assumptions
///
/// - `line` is one of a unit's lines, `unit + i · share.units` for an `i` below its share.
///
/// # Guarantees
///
/// - True exactly for the lines of the run, so a walk that skips the others reads and writes
///   each line of the run once.
#[cube]
pub fn run_holds_line<N: Size>(line: usize, #[comptime] share: RunShare) -> bool {
    let width = N::value();
    let lines = comptime!(share.lines_at_width(width));
    lines.is_multiple_of(share.units) || line < lines
}
