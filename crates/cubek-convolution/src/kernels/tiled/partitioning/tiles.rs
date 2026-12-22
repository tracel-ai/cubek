use super::{ConvBlock, ConvPartitioning, ConvStep};
use crate::kernels::tiled::{ConvProblem, ConvRoles, CubeStagedConvSettings, P};
use cubecl::tile::launch::CopyEngine;
use cubecl::tile::stage::StagedOperands;
use cubecl::tile::{Dimension, Level, Levels, Partitioning, Space, StageStorage};
use cubek_microkernel::matmul::plane::{PlaneFragmentInstruction, PlaneFragmentMatmulMicrokernel};
use cubek_microkernel::matmul::{
    MatmulDim, MatmulMicrokernel, MatmulOperand, MatmulOperands, MatmulWorkItem,
};
use cubek_std::Hardware;
use cubek_std::microkernel::StageLayout;

/// The rows, columns and contraction depth of one matrix instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InstructionShape {
    pub row_cells: usize,
    pub column_cells: usize,
    pub depth_cells: usize,
}

impl From<&PlaneFragmentInstruction> for InstructionShape {
    fn from(instruction: &PlaneFragmentInstruction) -> Self {
        let [(_, rows), (_, columns), (_, depth)] = instruction.shape();
        Self {
            row_cells: rows,
            column_cells: columns,
            depth_cells: depth,
        }
    }
}

/// The cuts a routine states over the output's rows and columns, and over the contraction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConvTiles {
    pub roles: ConvRoles,
    pub plane: PlaneFragmentMatmulMicrokernel,
    pub settings: CubeStagedConvSettings,
    pub step: ConvStep,
    /// Elements one read of a stage fill brings along each input's innermost axis.
    pub runs: MatmulOperands<usize>,
}

impl ConvTiles {
    /// Blocks of the rhs a cube holds side by side: one per position across where the rhs lies
    /// along the dimension across, one otherwise.
    pub fn rhs_block_count(&self) -> usize {
        (self.roles.rhs_across()).map_or(1, |_| self.settings.across.get())
    }

    /// The tiles `settings` ask of `problem`, over the instruction `plane` contracts through.
    pub fn new(
        problem: &ConvProblem,
        plane: &PlaneFragmentMatmulMicrokernel,
        settings: &CubeStagedConvSettings,
    ) -> Self {
        let step = ConvStep::new(
            problem,
            InstructionShape::from(&plane.instruction()).depth_cells,
        );
        let roles = problem.roles();
        let instruction = InstructionShape::from(&plane.instruction());
        let run = |operand| run_cells(&roles, &instruction, &step, operand);
        let cells = |operand| settings.vectors.cells(run(operand));
        let runs = MatmulOperands {
            lhs: cells(MatmulOperand::Lhs),
            rhs: cells(MatmulOperand::Rhs),
            out: run(MatmulOperand::Out),
        };
        Self {
            roles,
            plane: *plane,
            settings: *settings,
            step,
            runs,
        }
    }

    /// The storage of stages whose innermost box is `leaf`. A step over two contracted dimensions
    /// keeps its rows in order: where they run along the contraction, a fragment loads a row as one
    /// run across both dimensions, which padding would break.
    pub fn storage_of(&self, leaf: &Space) -> StageStorage {
        let layout = match self.step {
            ConvStep::Alone { .. } => self.settings.microkernel.stage_layout,
            ConvStep::Beside { .. } => StageLayout::Blocks,
        };
        self.plane.read_by(
            layout.storage(leaf, leaf.extents().collect()),
            CopyEngine::Units,
        )
    }
}

impl ConvTiles {
    /// What one cube covers of the output, with a stage `depth` cells deep.
    pub fn block(&self, depth: usize) -> ConvBlock {
        let (fragments, planes) = (
            self.settings.microkernel.plane,
            self.settings.microkernel.planes,
        );
        ConvBlock {
            rows: self.instruction().row_cells * fragments.along_m.get() * planes.along_m.get(),
            across: self.settings.across.get(),
            columns: self.instruction().column_cells
                * fragments.along_n.get()
                * planes.along_n.get(),
            depth,
        }
    }

    /// How the stages hold their cells: tiles of the innermost box `problem`'s launch cuts, their
    /// rows laid as the settings name and the instruction reads them. Built once, so the stage is
    /// sized with the very storage that is launched.
    pub fn storage(&self, problem: &ConvProblem) -> StageStorage {
        let (dimension, _) = self.step.walk(&self.roles, problem);
        let partitioning = Partitioning::new(problem.space(), self.levels((dimension, 1)));
        self.storage_of(&partitioning.leaf())
    }

    /// Bytes of shared memory a single stage of `steps` instruction steps holds on `hw` laid out as
    /// `storage`.
    pub fn stage_bytes(
        &self,
        hw: &Hardware,
        item: &MatmulWorkItem,
        storage: &StageStorage,
        steps: usize,
    ) -> usize {
        self.block(steps * self.instruction().depth_cells)
            .stage(&self.roles)
            .bytes(
                hw,
                StagedOperands::Both,
                item,
                storage,
                self.plane.statement().orders,
                cubek_microkernel::matmul::MatmulOperands::AS_BOUND,
                item.packings(),
                |_| CopyEngine::Units,
            )
    }

    /// The dimension a stage walks and the steps along it, and the contraction cells that holds:
    /// the most steps up to the setting's that divide the walk (a stage never overhangs) and fit
    /// `budget` of shared memory laid out as `storage`, a slot for each stage in flight.
    pub fn stage(
        &self,
        hw: &Hardware,
        problem: &ConvProblem,
        storage: &StageStorage,
        budget: usize,
    ) -> ((Dimension, usize), usize) {
        let (dimension, total) = self.step.walk(&self.roles, problem);
        // A slot for every stage in flight, the most the tile lays its ring in. A single slot
        // shares its bytes with the bounce window, the larger of the two held.
        let item = problem.work_item();
        let contracted = self.contracted(problem);
        let depth = self.instruction().depth_cells;
        let fits = |steps: usize| {
            let stages = contracted.div_ceil(steps * depth);
            let pipelining =
                ConvPartitioning::pipelining_over(stages, self.settings.microkernel.pipelining);
            pipelining.stage_count() * self.stage_bytes(hw, &item, storage, steps) <= budget
        };
        let divisor = (1..=self.settings.stage_steps.get().min(total))
            .rev()
            .find(|&steps| total % steps == 0 && fits(steps))
            .unwrap_or(1);
        // A walk with no divisor in reach (a prime one) would run a stage a step, so its whole
        // walk is one stage where that fits.
        let whole = (divisor == 1 && total > 1)
            .then_some(total)
            .filter(|&steps| fits(steps));
        let steps = whole.unwrap_or(divisor);
        ((dimension, steps), steps * self.instruction().depth_cells)
    }

    /// The contraction cells one owner walks over its box of `problem`, the cut steps counted
    /// whole.
    pub fn contracted(&self, problem: &ConvProblem) -> usize {
        let (beside, k) = (self.roles.contracted.beside, self.roles.dimensions().k);
        self.roles
            .contracted
            .in_order()
            .map(|dimension| {
                let extent = problem.extent(dimension);
                match (Some(dimension) == beside, dimension == k) {
                    (true, _) => extent.next_multiple_of(self.step.beside()),
                    (_, true) => extent.next_multiple_of(self.step.cells()),
                    _ => extent,
                }
            })
            .product()
    }

    /// Elements one read or write of a launch of `block` brings along each operand's innermost
    /// dimension: the stage fill's runs, and the output's, which a cube writes by its whole box.
    pub fn runs(&self, block: &ConvBlock) -> MatmulOperands<usize> {
        let out = match self.roles.dimensions().dim(self.roles.inner.out) {
            Some(MatmulDim::M) => block.rows,
            Some(MatmulDim::N) => block.columns,
            Some(MatmulDim::K) | None => 1,
        };
        MatmulOperands { out, ..self.runs }
    }

    /// The levels of a launch whose stages walk `stage`: its planes' tiles, every contracted cell
    /// walked, a cube for every box of the output and one for every batch.
    pub fn levels(&self, stage: (Dimension, usize)) -> Vec<Level> {
        let dimensions = self.roles.dimensions();
        let planes = self.settings.microkernel.planes;
        let across = self.roles.free.across;
        let plane_tiles: Vec<_> = [
            (dimensions.m, planes.along_m.get()),
            (dimensions.n, planes.along_n.get()),
        ]
        .into_iter()
        .chain(across.map(|across| (across, self.settings.across.get())))
        .collect();
        // Flattened rows hold the batch, so they take the grid's X, the widest axis.
        let grid = match dimensions.m == P {
            true => [dimensions.m, dimensions.n],
            false => [dimensions.n, dimensions.m],
        };
        let cubes: Vec<_> = grid.into_iter().chain(across).collect();
        self.leaf(stage)
            .planes(&plane_tiles)
            .walk_every(&self.roles.contracted.in_order().collect::<Vec<_>>())
            .cubes(&cubes)
            .batches(&self.roles.free.outer)
            .build()
    }
}

impl ConvTiles {
    /// The rows, columns and depth of the instruction the plane contracts through.
    fn instruction(&self) -> InstructionShape {
        InstructionShape::from(&self.plane.instruction())
    }

    /// The edge of the innermost box along each dimension.
    fn leaf_block(&self) -> impl Iterator<Item = (Dimension, usize)> {
        let dimensions = self.roles.dimensions();
        let beside = (self.roles.contracted.beside).map(|beside| (beside, self.step.beside()));
        [
            (dimensions.m, self.instruction().row_cells),
            (dimensions.n, self.instruction().column_cells),
        ]
        .into_iter()
        .chain(beside)
        .chain([(dimensions.k, self.step.cells())])
    }

    fn leaf(&self, stage: (Dimension, usize)) -> Levels {
        let dimensions = self.roles.dimensions();
        let fragments = self.settings.microkernel.plane;
        Levels::leaf(&self.leaf_block().collect::<Vec<_>>())
            .walk(&[
                (dimensions.m, fragments.along_m.get()),
                (dimensions.n, fragments.along_n.get()),
            ])
            .walk(&[stage])
    }
}

/// The cells of `operand` one instruction tile holds along its innermost axis.
fn run_cells(
    roles: &ConvRoles,
    instruction: &InstructionShape,
    step: &ConvStep,
    operand: MatmulOperand,
) -> usize {
    match roles.dimensions().dim(roles.inner.get(operand)) {
        Some(MatmulDim::M) => instruction.row_cells,
        Some(MatmulDim::N) => instruction.column_cells,
        Some(MatmulDim::K) => step.cells(),
        None => 1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::components::ConvolutionOperation;
    use crate::eval::benchmarks::Conv2dProblem;
    use crate::eval::benchmarks::settings;
    use crate::kernels::tiled::routines::test_support::{
        cmma_only, dense, few_channels_deep_filter, mma_only,
    };
    use crate::kernels::tiled::{ConvProblem, CubeStagedConvSettings};
    use cubecl::tile::StageStorage;
    use cubecl::tile::launch::VectorRequirement;
    use cubecl::tile::stage::RowChunks;
    use cubek_microkernel::matmul::MatmulOperand;
    use cubek_std::Hardware;
    use cubek_std::microkernel::StageLayout;

    const BUDGET_BYTES: usize = 48 * 1024;

    /// The tiles of the 2x2 grid on the mma device on `problem`.
    fn tiles(problem: &ConvProblem) -> ConvTiles {
        let settings = settings::F2X2_P2X2_T16;
        let plane = settings
            .plane(&mma_only(), problem)
            .expect("the device offers mma");
        ConvTiles::new(problem, &plane, &settings)
    }

    /// The steps a stage of the Mma 2x2 grid holds on `problem`, within `budget`.
    fn steps(problem: &ConvProblem, budget: usize) -> usize {
        let tiles = tiles(problem);
        let storage = tiles.storage(problem);
        tiles.stage(&mma_only(), problem, &storage, budget).0.1
    }

    /// The forward of three channels under an 11 wide filter at stride four, six steps of eight.
    fn alexnet_like() -> ConvProblem {
        ConvProblem::from(&few_channels_deep_filter())
    }

    /// A weight backward whose walk is seven steps of eight, a prime count, takes it whole as one
    /// stage.
    #[test]
    fn a_prime_walk_is_one_stage() {
        let problem = ConvProblem::from(&Conv2dProblem {
            operation: ConvolutionOperation::BackwardWeight,
            ..dense()
        });
        assert_eq!(steps(&problem, BUDGET_BYTES), 7);
        assert_eq!(steps(&problem, 1024), 1);
    }

    /// A walk with a divisor in reach keeps it: six steps of the AlexNet-like forward run three
    /// at a time.
    #[test]
    fn a_walk_with_a_divisor_keeps_it() {
        let problem = alexnet_like();
        assert_eq!(steps(&problem, BUDGET_BYTES), 3);
    }

    /// A budget that holds two steps but not three takes a walk of six down from three to two.
    #[test]
    fn a_stage_walks_down_to_the_budget() {
        let problem = alexnet_like();
        let tiles = tiles(&problem);
        let storage = tiles.storage(&problem);
        let two = tiles.stage_bytes(&mma_only(), &problem.work_item(), &storage, 2);
        assert_eq!(steps(&problem, two), 2);
    }

    /// The tiles of `settings` on `problem`, on `hw`.
    fn tiles_on(
        hw: &Hardware,
        problem: &ConvProblem,
        settings: &CubeStagedConvSettings,
    ) -> ConvTiles {
        let (plane, _) = settings
            .plane(hw, problem)
            .expect("the device offers the instruction");
        ConvTiles::new(problem, &plane, settings)
    }

    /// How a stage of the base setting lays its rows on `hw`.
    fn row_chunks(hw: &Hardware) -> RowChunks {
        let problem = ConvProblem::from(&dense());
        match tiles_on(hw, &problem, &settings::F2X2_P2X2_T16).storage(&problem) {
            StageStorage::Tiled { chunks, .. } => chunks,
            storage => panic!("a convolution stages in tiles, not {storage:?}"),
        }
    }

    /// A stage's rows take the arrangement its instruction reads: padded for a cmma fragment, swizzled
    /// for a manual mma.
    #[test]
    fn a_stage_arranges_its_rows_as_its_instruction_reads_them() {
        assert_eq!(row_chunks(&cmma_only()), RowChunks::Padded);
        assert_eq!(row_chunks(&mma_only()), RowChunks::Swizzled);
    }

    /// Padding gives each 32 byte row of a stage a chunk more than its rows in order take.
    #[test]
    fn padded_rows_take_a_chunk_each() {
        let problem = ConvProblem::from(&dense());
        let hw = cmma_only();
        let bytes = |settings: CubeStagedConvSettings| {
            let tiles = tiles_on(&hw, &problem, &settings);
            tiles.stage_bytes(&hw, &problem.work_item(), &tiles.storage(&problem), 1)
        };
        let spread = settings::F2X2_P2X2_T16;
        let mut in_order = spread;
        in_order.microkernel.stage_layout = StageLayout::Blocks;
        assert_eq!(2 * bytes(spread), 3 * bytes(in_order));
    }

    /// A double ring's two stages fit the budget together.
    #[test]
    fn a_ring_counts_every_stage_it_holds() {
        let problem = ConvProblem::from(&dense());
        let hw = cmma_only();
        let settings = settings::F2X2_P2X2_T16;
        let single = tiles_on(&hw, &problem, &settings);
        let double = tiles_on(&hw, &problem, &settings.double_ring());
        let storage = single.storage(&problem);
        let two = single.stage_bytes(&hw, &problem.work_item(), &storage, 2);
        assert_eq!(single.stage(&hw, &problem, &storage, two).0.1, 2);
        assert_eq!(double.stage(&hw, &problem, &storage, two).0.1, 1);
    }

    /// A stage fill requires the runs of both inputs, and none of the output.
    #[test]
    fn a_staged_fill_requires_runs_of_both_inputs() {
        let problem = ConvProblem::from(&dense());
        let partitioning = ConvPartitioning::cube_staged(&mma_only(), &problem, &tiles(&problem));
        let operands: Vec<_> = partitioning
            .fill_requirements()
            .map(|requirement| match requirement {
                VectorRequirement::Access { operand, .. } => operand,
                _ => unreachable!("a fill requires accesses only"),
            })
            .collect();
        assert_eq!(operands, [MatmulOperand::Lhs, MatmulOperand::Rhs]);
    }
}
