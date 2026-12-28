use cubecl::{self as cubecl, cube, prelude::*};

/// Which lines of a row each unit of a team holds: of a step's row, and of the query or the output
/// row its unit meets them with.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum LineDeal {
    /// In turn, a line a unit, so a team's loads lie side by side.
    InTurn,
    /// Each of the row's `parts` equal parts cut into a run of neighbouring lines a unit, so a
    /// word that holds several lines is one unit's.
    Runs { parts: usize },
}

impl LineDeal {
    /// Lines a row of `lines` is dealt at a time: a part of it, or a line for each of `units` in
    /// turn.
    fn part_line_count(self, lines: usize, units: usize) -> usize {
        match self {
            Self::InTurn => units,
            Self::Runs { parts } => lines / parts,
        }
    }

    /// Neighbouring lines of each part of a row of `lines` that one of `units` holds, the last of
    /// them fewer where the units do not divide the part.
    pub(crate) fn run_line_count(self, lines: usize, units: usize) -> usize {
        self.part_line_count(lines, units).div_ceil(units)
    }
}

/// Rows of `line_count` lines, each dealt alike to the units of a team.
///
/// # Assumptions
///
/// - `line_count` and `units_per_step_count` are not zero, and the parts of a
///   [`LineDeal::Runs`] divide `line_count`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct DealtRows {
    pub row_count: usize,
    pub line_count: usize,
    pub deal: LineDeal,
    pub units_per_step_count: usize,
}

impl DealtRows {
    /// Lines of each part of a row.
    pub(crate) fn part_line_count(self) -> usize {
        self.deal
            .part_line_count(self.line_count, self.units_per_step_count)
    }

    /// Neighbouring lines of each part one unit holds.
    pub(crate) fn run_line_count(self) -> usize {
        self.deal
            .run_line_count(self.line_count, self.units_per_step_count)
    }

    /// The most lines of a row one unit holds.
    pub(crate) fn lines_per_unit(self) -> usize {
        self.line_count.div_ceil(self.part_line_count()) * self.run_line_count()
    }

    /// Whether the units share each part evenly, every one holding a line in every slot.
    fn shares_evenly(self) -> bool {
        self.part_line_count()
            .is_multiple_of(self.units_per_step_count)
    }
}

/// Rows in one unit's registers: of each, the lines its deal gives the unit, a row's together.
#[derive(CubeType)]
pub struct HeldRows<EA: Float, N: Size> {
    pub lines: Array<Vector<EA, N>>,
    #[cube(comptime)]
    pub rows: DealtRows,
}

#[cube]
impl<EA: Float, N: Size> HeldRows<EA, N> {
    /// The line of a row that unit `lane` of its team holds in `slot`, past the row's lines where
    /// it holds none.
    pub(crate) fn line(&self, lane: usize, slot: usize) -> usize {
        let rows = comptime!(self.rows);
        dealt_line(
            lane,
            slot,
            rows.part_line_count(),
            rows.run_line_count(),
            rows.line_count,
            rows.shares_evenly(),
        )
    }
}

/// [`HeldRows::line`] of a row of `line_count` lines dealt `part_line_count` at a time in runs of
/// `run_line_count`, `shared_evenly` where every unit holds a whole run of each part.
///
/// # Assumptions
///
/// - `lane` is a unit of the team, and `slot` one of the lines it has room for.
#[cube(harness)]
fn dealt_line(
    lane: usize,
    slot: usize,
    part_line_count: usize,
    run_line_count: usize,
    line_count: usize,
    #[comptime] shared_evenly: bool,
) -> usize {
    let line_in_part = lane * run_line_count + slot % run_line_count;
    let line = slot / run_line_count * part_line_count + line_in_part;
    if shared_evenly {
        line
    } else {
        select(line_in_part < part_line_count, line, line_count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate cubecl as cubecl_runtime;
    use cubecl_runtime::TestRuntime;

    /// The lines each unit holds of one of `rows`, one list a unit, the lines past the row left
    /// out.
    fn dealt(rows: DealtRows) -> Vec<Vec<usize>> {
        (0..rows.units_per_step_count)
            .map(|lane| {
                (0..rows.lines_per_unit())
                    .map(|slot| {
                        dealt_line::harness::<TestRuntime>(
                            lane,
                            slot,
                            rows.part_line_count(),
                            rows.run_line_count(),
                            rows.line_count,
                            rows.shares_evenly(),
                        )
                    })
                    .filter(|line| *line < rows.line_count)
                    .collect()
            })
            .collect()
    }

    #[test]
    fn a_run_holds_neighbouring_lines_of_each_part() {
        let rows = DealtRows {
            row_count: 1,
            line_count: 16,
            deal: LineDeal::Runs { parts: 2 },
            units_per_step_count: 4,
        };
        assert_eq!(
            dealt(rows),
            [[0, 1, 8, 9], [2, 3, 10, 11], [4, 5, 12, 13], [6, 7, 14, 15]]
        );
    }

    /// Whatever the deal, a row whose lines the units do not divide is held once.
    #[test]
    fn every_line_is_held_by_one_unit() {
        for deal in [
            LineDeal::InTurn,
            LineDeal::Runs { parts: 1 },
            LineDeal::Runs { parts: 2 },
        ] {
            let rows = DealtRows {
                row_count: 1,
                line_count: 20,
                deal,
                units_per_step_count: 8,
            };
            let mut held = dealt(rows).concat();
            held.sort_unstable();
            assert_eq!(held, (0..20).collect::<Vec<_>>(), "{deal:?}");
        }
    }
}
