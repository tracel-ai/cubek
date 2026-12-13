//! The columns a plane's units lie across where its lines run across the reduced dimension: lines
//! of rows side by side, so that one load of the plane reads whole memory transactions.

use crate::reduce::{BATCH, REDUCED, ReduceWorkItem};
use cubecl::tile::{Dimension, Levels};
use cubek_std::Hardware;

/// The lines of rows a plane's units lie across side by side, a column of units a line, each
/// column's units taking the reduced dimension in turns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowColumns {
    /// Units of the plane.
    pub lane_count: usize,
    /// Lines of rows the plane lies across.
    pub column_count: usize,
}

impl RowColumns {
    /// A plane of `lanes` units across as many lines of rows, `width` wide, as `row_lines` lines
    /// of rows allow: one where `item`'s lines run along the reduced dimension, consecutive lanes
    /// then reading consecutive lines of one row. Where they run across it, a lane reads a line of
    /// rows at one position of the reduced dimension, so a plane one line wide reads part of a
    /// transaction a lane and leaves the rest to whichever plane reads the next line; as many lines
    /// as one transaction holds fill it. A power of two, so a column's units are a run of lane bits.
    ///
    /// # Assumptions
    ///
    /// - `width` is at least one.
    pub fn across(
        hw: &Hardware,
        item: &ReduceWorkItem,
        width: usize,
        row_lines: usize,
        lanes: usize,
    ) -> Self {
        if item.lines_along == REDUCED {
            return Self {
                lane_count: lanes,
                column_count: 1,
            };
        }
        let line_bytes = width * item.input.size();
        let filling = (hw.transaction_bytes() / line_bytes)
            .min(lanes)
            .min(row_lines)
            .max(1);
        Self {
            lane_count: lanes,
            column_count: 1 << filling.ilog2(),
        }
    }

    /// A plane of `lanes` units across `columns` lines of `item`'s rows, as a columns read takes
    /// them.
    ///
    /// # Assumptions
    ///
    /// - The columns spread over the lanes ([`spreads`](Self::spreads)).
    /// - `item`'s lines run across the reduced dimension, each lane its own row's.
    ///
    /// # Panics
    ///
    /// - Where the columns do not spread over the lanes.
    /// - Where `item`'s lines run along the reduced dimension.
    pub fn new(item: &ReduceWorkItem, lanes: usize, columns: usize) -> Self {
        let row_columns = Self {
            lane_count: lanes,
            column_count: columns,
        };
        assert!(
            row_columns.spreads(),
            "RowColumns: {columns} columns of {lanes} lanes, which they do not spread over"
        );
        assert!(
            item.lines_along != REDUCED,
            "RowColumns: columns of lines along the reduced dimension"
        );
        row_columns
    }

    /// Whether the plane's units lie across its columns, a run of lane bits a column.
    pub const fn spreads(&self) -> bool {
        self.lane_count.is_power_of_two()
            && self.column_count.is_power_of_two()
            && self.column_count <= self.lane_count
    }

    /// The units a plane of the launch holds, a cube of `planes` such planes: the whole cube where
    /// its levels ([`cube_levels`](Self::cube_levels)) state no plane, one line across, and a
    /// plane's units where they split the cube into planes.
    pub fn launch_plane_width_at_plane_count(&self, planes: usize) -> usize {
        match self.column_count {
            1 => self.lane_count * planes,
            _ => self.lane_count,
        }
    }

    /// The levels of a plane that lie across boxes of rows `owner` side by side: the one box, read
    /// flat, or a column of units a box ([`plane_columns`](Self::plane_columns)).
    pub fn plane_levels(&self, owner: &[(Dimension, usize)]) -> Levels {
        match self.column_count {
            1 => Levels::leaf(owner),
            _ => self.plane_columns(owner),
        }
    }

    /// The levels of a plane that lie across its columns of boxes of rows `owner`, every step
    /// along the reduced dimension the plane's to walk.
    pub fn plane_columns(&self, owner: &[(Dimension, usize)]) -> Levels {
        self.units_across(owner).walk_every(&[REDUCED])
    }

    /// The levels of a cube of `planes` such planes that lie across boxes of rows `owner` side by
    /// side: the one box, read flat by all of its units, or a column of each plane's units a box
    /// ([`cube_columns`](Self::cube_columns)).
    pub fn cube_levels(&self, owner: &[(Dimension, usize)], planes: usize) -> Levels {
        match self.column_count {
            1 => Levels::leaf(owner),
            _ => self.cube_columns(owner, planes),
        }
    }

    /// [`plane_columns`](Self::plane_columns) of each of `planes` planes, the planes after one
    /// another along the reduced dimension.
    pub fn cube_columns(&self, owner: &[(Dimension, usize)], planes: usize) -> Levels {
        self.units_across(owner)
            .planes(&[(REDUCED, planes)])
            .walk_every(&[REDUCED])
    }

    /// The levels below a plane or a cube that lie its units across the columns of boxes of rows
    /// `owner`, a column's units taking the reduced dimension in turns, one line of a row each: the
    /// leaf is one position of the reduced dimension of `owner`. The reduced dimension is the
    /// units' innermost, so a column's units hold the low bits of the lane.
    fn units_across(&self, owner: &[(Dimension, usize)]) -> Levels {
        let mut leaf = owner.to_vec();
        leaf.push((REDUCED, 1));
        Levels::leaf(&leaf).units(&[
            (BATCH, self.column_count),
            (REDUCED, self.lane_count / self.column_count),
        ])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reduce::{ReduceOperation, ReduceWrites};
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::space::ComputeScope;
    use cubecl::tile::{Partitioning, Space};
    use cubek_std::devices;

    const LINE_LANE_COUNT: usize = 4;
    const LANE_COUNT: usize = 32;

    #[test]
    fn a_column_a_lane_spreads_across() {
        assert!(
            RowColumns {
                lane_count: LANE_COUNT,
                column_count: LANE_COUNT
            }
            .spreads()
        );
    }

    #[test]
    fn more_columns_than_lanes_do_not() {
        assert!(
            !RowColumns {
                lane_count: LANE_COUNT,
                column_count: 2 * LANE_COUNT
            }
            .spreads()
        );
    }

    /// Forty-eight lanes in four columns: twelve a column, no run of lane bits.
    #[test]
    fn lanes_short_of_a_power_of_two_do_not() {
        assert!(
            !RowColumns {
                lane_count: 48,
                column_count: 4
            }
            .spreads()
        );
    }

    /// A sum of f32 values, its lines along `lines_along`.
    fn item(lines_along: Dimension) -> ReduceWorkItem {
        let f32 = ElemType::Float(FloatKind::F32);
        ReduceWorkItem {
            operation: ReduceOperation::Sum,
            input: f32,
            accumulator: f32,
            lines_along,
            writes: ReduceWrites::Values,
        }
    }

    #[test]
    fn lines_along_the_row_lie_one_across() {
        let hw = devices::m2_pro();
        assert_eq!(
            RowColumns::across(&hw, &item(REDUCED), LINE_LANE_COUNT, LANE_COUNT, LANE_COUNT)
                .column_count,
            1
        );
    }

    /// Lines across it fill one memory transaction.
    #[test]
    fn lines_across_the_rows_fill_a_transaction() {
        let hw = devices::m2_pro();
        let line_bytes = LINE_LANE_COUNT * size_of::<f32>();
        assert_eq!(
            RowColumns::across(&hw, &item(BATCH), LINE_LANE_COUNT, LANE_COUNT, LANE_COUNT)
                .column_count,
            hw.transaction_bytes() / line_bytes
        );
    }

    #[test]
    fn no_more_lines_than_there_are() {
        let hw = devices::m2_pro();
        assert_eq!(
            RowColumns::across(&hw, &item(BATCH), LINE_LANE_COUNT, 1, LANE_COUNT).column_count,
            1
        );
    }

    /// A power of two, where the lines of rows are not.
    #[test]
    fn as_many_lines_as_a_power_of_two() {
        let hw = devices::m2_pro();
        let lines = RowColumns::across(&hw, &item(BATCH), 1, 3, LANE_COUNT).column_count;
        assert_eq!(lines, 2);
    }

    #[test]
    fn a_columns_units_take_the_reduced_dimension_in_turns() {
        const COLUMN_COUNT: usize = 2;
        const COLUMN_LANE_COUNT: usize = 16;
        let space = Space::new(&[
            (BATCH, COLUMN_COUNT * LINE_LANE_COUNT),
            (REDUCED, COLUMN_LANE_COUNT),
        ]);
        let levels = RowColumns {
            lane_count: COLUMN_COUNT * COLUMN_LANE_COUNT,
            column_count: COLUMN_COUNT,
        }
        .units_across(&[(BATCH, LINE_LANE_COUNT)])
        .planes(&[(BATCH, 1)]);
        let partitioning = Partitioning::new(space, levels.build());
        let plane = partitioning.box_of(ComputeScope::Plane);
        assert_eq!(
            [plane.extent(BATCH), plane.extent(REDUCED)],
            [COLUMN_COUNT * LINE_LANE_COUNT, COLUMN_LANE_COUNT]
        );
    }

    /// One line wide, the plane's box of rows is the leaf: no level cuts it to units.
    #[test]
    fn one_line_across_is_the_owners_box() {
        let levels = RowColumns {
            lane_count: LANE_COUNT,
            column_count: 1,
        }
        .plane_levels(&[(BATCH, LINE_LANE_COUNT)])
        .build();
        assert_eq!(levels, Levels::leaf(&[(BATCH, LINE_LANE_COUNT)]).build());
    }

    /// A cube's planes take the reduced dimension after one another.
    #[test]
    fn a_cubes_planes_follow_one_another_along_the_reduced_dimension() {
        const COLUMN_COUNT: usize = 2;
        const PLANE_COUNT: usize = 4;
        let positions = LANE_COUNT / COLUMN_COUNT * PLANE_COUNT;
        let space = Space::new(&[
            (BATCH, COLUMN_COUNT * LINE_LANE_COUNT),
            (REDUCED, positions),
        ]);
        let levels = RowColumns {
            lane_count: LANE_COUNT,
            column_count: COLUMN_COUNT,
        }
        .cube_columns(&[(BATCH, LINE_LANE_COUNT)], PLANE_COUNT)
        .cubes(&[BATCH]);
        let partitioning = Partitioning::new(space, levels.build());
        let cube = partitioning.box_of(ComputeScope::Cube);
        assert_eq!(cube.extent(REDUCED), positions);
    }

    /// One line wide, a cube's box of rows is the leaf too.
    #[test]
    fn one_line_across_a_cube_is_the_owners_box() {
        const PLANE_COUNT: usize = 4;
        let levels = RowColumns {
            lane_count: LANE_COUNT,
            column_count: 1,
        }
        .cube_levels(&[(BATCH, LINE_LANE_COUNT)], PLANE_COUNT)
        .build();
        assert_eq!(levels, Levels::leaf(&[(BATCH, LINE_LANE_COUNT)]).build());
    }

    /// Several lines wide, a plane's levels are its columns.
    #[test]
    fn several_lines_across_are_columns() {
        const COLUMN_COUNT: usize = 2;
        let owner = [(BATCH, LINE_LANE_COUNT)];
        let levels = RowColumns {
            lane_count: LANE_COUNT,
            column_count: COLUMN_COUNT,
        }
        .plane_levels(&owner)
        .build();
        assert_eq!(
            levels,
            RowColumns {
                lane_count: LANE_COUNT,
                column_count: COLUMN_COUNT
            }
            .plane_columns(&owner)
            .build()
        );
    }

    /// Several lines wide, a cube's levels are its columns.
    #[test]
    fn several_lines_across_a_cube_are_columns() {
        const COLUMN_COUNT: usize = 2;
        const PLANE_COUNT: usize = 4;
        let owner = [(BATCH, LINE_LANE_COUNT)];
        let levels = RowColumns {
            lane_count: LANE_COUNT,
            column_count: COLUMN_COUNT,
        }
        .cube_levels(&owner, PLANE_COUNT)
        .build();
        let columns = RowColumns {
            lane_count: LANE_COUNT,
            column_count: COLUMN_COUNT,
        }
        .cube_columns(&owner, PLANE_COUNT)
        .build();
        assert_eq!(levels, columns);
    }
}
