use crate::kernels::tiled::ConvProblem;
use cubecl::tile::space::ComputeScope;
use cubek_compose::PreparedLaunch;

/// How a launch's boxes lie over its problem, along the rows, the positions across and the
/// columns: what a caller measuring the settings judges a setting's waste by.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConvCoverage {
    /// Cells the boxes cover, a box overhanging an edge counted whole.
    pub covered_cells: usize,
    /// Cells of the problem the boxes cover.
    pub problem_cells: usize,
    /// Cubes the grid spawns: one a box, for every outer position.
    pub cube_count: usize,
}

impl ConvCoverage {
    /// How `prepared`'s cube boxes lie over `problem`, along the rows, the positions across, and
    /// the columns.
    pub(crate) fn of(prepared: &PreparedLaunch, problem: &ConvProblem) -> Self {
        let roles = problem.roles();
        let dimensions = roles.dimensions();
        let cube_box = prepared
            .blueprint()
            .partitioning()
            .box_of(ComputeScope::Cube);
        let extents = [
            problem.extent(dimensions.m),
            problem.across_extent(),
            problem.extent(dimensions.n),
        ];
        let cuts = [
            cube_box.extent(dimensions.m),
            roles
                .free
                .across
                .map_or(1, |across| cube_box.extent(across)),
            cube_box.extent(dimensions.n),
        ];
        let boxes = [0, 1, 2].map(|dimension| extents[dimension].div_ceil(cuts[dimension]));
        Self {
            covered_cells: (0..3)
                .map(|dimension| boxes[dimension] * cuts[dimension])
                .product(),
            problem_cells: extents.iter().product(),
            cube_count: boxes.iter().product::<usize>() * problem.outer_extent(),
        }
    }
}

/// The rows, columns and contraction depth of one matrix instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InstructionShape {
    pub row_cells: usize,
    pub column_cells: usize,
    pub depth_cells: usize,
}
