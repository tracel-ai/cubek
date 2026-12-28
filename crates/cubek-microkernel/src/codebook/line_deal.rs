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
    /// The most lines of a row of `lines` one unit of `units_per_step` holds.
    pub fn lines_per_unit(self, lines: usize, units_per_step: usize) -> usize {
        match self {
            Self::InTurn => lines.div_ceil(units_per_step),
            Self::Runs { parts } => parts * (lines / parts).div_ceil(units_per_step),
        }
    }
}

/// The line of a row of `lines` that unit `lane` of its team of `units_per_step` holds in `slot`,
/// `lines` or past it where it holds none.
#[cube(harness)]
pub fn dealt_line(
    lane: usize,
    #[comptime] slot: usize,
    #[comptime] deal: LineDeal,
    #[comptime] lines: usize,
    #[comptime] units_per_step: usize,
) -> usize {
    match deal {
        LineDeal::InTurn => lane + slot * units_per_step,
        LineDeal::Runs { parts } => {
            let part_lines = comptime!(lines / parts);
            let run = comptime!(part_lines.div_ceil(units_per_step));
            let line = lane * run + comptime!(slot % run);
            let first = comptime!(slot / run * part_lines);
            if part_lines.is_multiple_of(units_per_step) {
                first + line
            } else {
                select(line < part_lines, first + line, lines)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate cubecl as cubecl_runtime;
    use cubecl_runtime::TestRuntime;

    /// The lines each of `units_per_step` units holds of a row of `lines`, one list a unit, the
    /// lines past the row left out.
    fn dealt(deal: LineDeal, lines: usize, units_per_step: usize) -> Vec<Vec<usize>> {
        (0..units_per_step)
            .map(|lane| {
                (0..deal.lines_per_unit(lines, units_per_step))
                    .map(|slot| {
                        dealt_line::harness::<TestRuntime>(lane, slot, deal, lines, units_per_step)
                    })
                    .filter(|line| *line < lines)
                    .collect()
            })
            .collect()
    }

    #[test]
    fn a_run_holds_neighbouring_lines_of_each_part() {
        let deal = LineDeal::Runs { parts: 2 };
        assert_eq!(
            dealt(deal, 16, 4),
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
            let mut held = dealt(deal, 20, 8).concat();
            held.sort_unstable();
            assert_eq!(held, (0..20).collect::<Vec<_>>(), "{deal:?}");
        }
    }
}
