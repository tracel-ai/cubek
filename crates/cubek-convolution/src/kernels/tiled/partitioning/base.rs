use super::{ConvBlock, ConvTiles};
use crate::kernels::tiled::{ConvProblem, ConvRoles};
use core::num::NonZeroUsize;
use cubecl::ir::ElemType;
use cubecl::tile::launch::VectorRequirement;
use cubecl::tile::launch::{CopyEngine, MoveFill};
use cubecl::tile::space::PlaneOrder;
use cubecl::tile::stage::Pipelining;
use cubecl::tile::{Dimension, Level, Partitioning, Space, StageStorage};
use cubek_microkernel::matmul::cube::MatmulPlaneLayout;
use cubek_microkernel::matmul::unit::UnitRegistersMatmulMicrokernel;
use cubek_microkernel::matmul::{MatmulDim, MatmulOperand, MatmulOperands};
use cubek_std::Hardware;
use cubek_std::microkernel::{CubeStaging, GlobalStream};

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

/// How a launch places its contraction over the problem: a cube for every box of rows and
/// columns, its planes each owning a tile of it, the box walking every contracted cell.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConvPartitioning {
    partitioning: Partitioning,
    /// Elements one read or write brings along each operand's innermost axis.
    runs: MatmulOperands<usize>,
    /// What one cube covers, and the contraction cells its stage holds.
    block: ConvBlock,
    /// How the stages hold their cells.
    storage: StageStorage,
    /// Contraction cells one owner walks over its box, the cut steps counted whole.
    contracted_cells: usize,
    /// Blocks of the rhs a cube holds side by side: one per position across where the rhs lies
    /// along the dimension across, one otherwise.
    rhs_block_count: usize,
}

impl ConvPartitioning {
    /// A cube stages for all its planes, its stages within the shared memory `hw` gives a cube.
    ///
    /// # Assumptions
    ///
    /// `tiles` were built by [`ConvTiles::new`] for this `problem` and not changed since.
    pub fn cube_staged(hw: &Hardware, problem: &ConvProblem, tiles: &ConvTiles) -> Self {
        let storage = tiles.storage(problem);
        let (stage, depth) = tiles.stage(hw, problem, &storage, hw.shared_memory_budget());
        let block = tiles.block(depth);
        let partitioning = Partitioning::new(problem.space(), tiles.levels(stage));
        debug_assert_eq!(
            tiles.storage_of(&partitioning.leaf()),
            storage,
            "the stage is sized with the storage the launch holds"
        );
        Self {
            partitioning,
            runs: tiles.runs(&block),
            block,
            storage,
            contracted_cells: tiles.contracted(problem),
            rhs_block_count: tiles.rhs_block_count(),
        }
    }

    /// A plane of the launch for every box of the output, its units taking `blocks_per_plane` of
    /// them along the columns in turns, each contracting every contracted cell of its block from
    /// global memory in one leaf. Nothing is staged: the box a unit owns is what it reads for.
    pub fn unit_registers(
        problem: &ConvProblem,
        microkernel: &UnitRegistersMatmulMicrokernel,
        blocks_per_plane: usize,
        order: PlaneOrder,
    ) -> Self {
        placed_in_registers(problem, microkernel, blocks_per_plane, order)
    }

    /// A cube for every block slot of `problem`, its batch, and every box of its columns: `planes`
    /// of the cube each own `blocks_per_plane` of `microkernel`'s blocks along the columns, and a
    /// cube's rows are the whole output extent of `problem`.
    pub fn block_slots(
        problem: &ConvProblem,
        microkernel: &UnitRegistersMatmulMicrokernel,
        blocks_per_plane: usize,
        planes: MatmulPlaneLayout,
    ) -> Self {
        placed_in_block_slots(problem, microkernel, blocks_per_plane, planes)
    }

    /// The partitioning the tile engine places the kernel's cubes and planes by.
    pub fn tile_partitioning(&self) -> &Partitioning {
        &self.partitioning
    }

    /// The partitioning a launch compiles: this one with the dimension `roles` leave to the launch
    /// freed, so one kernel serves every extent of it. What the blueprint decides on (overhangs,
    /// widths) is read off the problem's own space, never off this one.
    pub fn kernel(&self, roles: &ConvRoles) -> Partitioning {
        with_dynamic_dimension(&self.partitioning, roles)
    }

    pub fn space(&self) -> &Space {
        self.partitioning.space()
    }

    /// Whether the tiles overhang `dimension`: a tile the problem's edge cuts short along it.
    pub fn overhangs(&self, dimension: Dimension) -> bool {
        self.partitioning.overhangs(dimension)
    }

    /// Whether the tiles overhang a dimension the window gathers the input over, where a read past
    /// the real extents lands off the input whatever the padding.
    pub fn overhangs_gathered(&self, roles: &ConvRoles) -> bool {
        overhangs_any(&self.partitioning, roles.gathered())
    }

    /// How the stages hold their cells.
    pub fn storage(&self) -> StageStorage {
        self.storage.clone()
    }

    /// Stages one cube walks over the whole contraction.
    pub fn stages(&self) -> usize {
        self.contracted_cells.div_ceil(self.block.depth)
    }

    /// `wanted` where the walk has a second stage to fill ahead, and one stage where it has not.
    pub fn pipelining(&self, wanted: Pipelining) -> Pipelining {
        Self::pipelining_over(self.stages(), wanted)
    }

    /// `wanted` where a walk of `stages` has a second stage to fill ahead, and one stage where it
    /// has not.
    pub fn pipelining_over(stages: usize, wanted: Pipelining) -> Pipelining {
        match stages {
            0 | 1 => Pipelining::SINGLE,
            _ => wanted,
        }
    }

    /// What one cube covers, and the contraction cells its stage holds.
    pub fn block(&self) -> ConvBlock {
        self.block
    }

    /// What one cube moves and computes: the cube's box of the output read over the whole
    /// contraction and written once, the cells its edge cuts short counted as spent, `pipelining`
    /// of its stages in flight, each in a slot of its own and filled by the units as stored: what
    /// its microkernel knows of its ring and its fill is the caller's to set.
    pub fn staging(
        &self,
        elements: &MatmulOperands<ElemType>,
        pipelining: Pipelining,
    ) -> CubeStaging {
        let boxes = self.boxes();
        let stream = |operand: MatmulOperand| {
            let size = elements.get(operand).size();
            GlobalStream {
                bytes: boxes.get(operand) * size as u64,
                run_bytes: self.runs.get(operand) * size,
            }
        };
        CubeStaging {
            shared_reads: 0,
            shared_writes: 0,
            operations: (2 * boxes.lhs * self.block.columns as u64) as f64,
            reads: vec![stream(MatmulOperand::Lhs), stream(MatmulOperand::Rhs)],
            writes: vec![stream(MatmulOperand::Out)],
            stages: self.stages() as u64,
            slot_count: pipelining.stage_count() as u32,
            drain_atomics: 0,
            pipelining,
            engine: CopyEngine::Units,
            fill: MoveFill::AsStored,
        }
    }

    /// Values of each operand one cube walks, each read once: its box's positions of the input and
    /// columns of every block of the rhs it holds over the whole contraction, and its box of the
    /// output.
    pub fn boxes(&self) -> MatmulOperands<u64> {
        values_walked(&self.block, self.contracted_cells, self.rhs_block_count)
    }

    /// How this partitioning's boxes lie over `problem`, along the rows, the positions across and
    /// the columns.
    pub fn coverage(&self, problem: &ConvProblem) -> ConvCoverage {
        coverage_of(&self.block, problem)
    }

    /// What a stage fill's own reads require of the inputs' widths: runs along each one's
    /// innermost axis.
    pub fn fill_requirements(&self) -> impl Iterator<Item = VectorRequirement<MatmulOperand>> + '_ {
        fill_requirements_of(&self.runs)
    }
}

/// A run of `runs` along each input's innermost axis, as an access requirement.
fn fill_requirements_of(
    runs: &MatmulOperands<usize>,
) -> impl Iterator<Item = VectorRequirement<MatmulOperand>> + '_ {
    [MatmulOperand::Lhs, MatmulOperand::Rhs]
        .into_iter()
        .map(|operand| VectorRequirement::Access {
            operand,
            elements: runs.get(operand),
        })
}

/// `partitioning` over `roles`' dimension left to the launch, so one kernel serves every extent of it.
fn with_dynamic_dimension(partitioning: &Partitioning, roles: &ConvRoles) -> Partitioning {
    let dynamic: Vec<Dimension> = roles.dynamic().into_iter().collect();
    Partitioning::new(
        partitioning.space().clone().with_dynamic(&dynamic),
        partitioning.levels().to_vec(),
    )
}

/// Whether the tiles of `partitioning` overhang any of `dimensions`.
fn overhangs_any(
    partitioning: &Partitioning,
    dimensions: impl IntoIterator<Item = Dimension>,
) -> bool {
    (dimensions.into_iter()).any(|dimension| partitioning.overhangs(dimension))
}

/// Values of each operand one cube of `block` walks over `contracted_cells`, each read once, the rhs
/// once for each of its `rhs_block_count` blocks.
fn values_walked(
    block: &ConvBlock,
    contracted_cells: usize,
    rhs_block_count: usize,
) -> MatmulOperands<u64> {
    let (rows, columns) = (block.positions() as u64, block.columns as u64);
    let contracted = contracted_cells as u64;
    MatmulOperands {
        lhs: rows * contracted,
        rhs: columns * contracted * rhs_block_count as u64,
        out: rows * columns,
    }
}

/// How the boxes of `block` lie over `problem`, along the rows, the positions across and the
/// columns.
fn coverage_of(block: &ConvBlock, problem: &ConvProblem) -> ConvCoverage {
    let roles = problem.roles();
    let dimensions = roles.dimensions();
    let extents = [
        problem.extent(dimensions.m),
        problem.across_extent(),
        problem.extent(dimensions.n),
    ];
    let cuts = [block.rows, block.across, block.columns];
    let boxes = [0, 1, 2].map(|dimension| extents[dimension].div_ceil(cuts[dimension]));
    ConvCoverage {
        covered_cells: (0..3)
            .map(|dimension| boxes[dimension] * cuts[dimension])
            .product(),
        problem_cells: extents.iter().product(),
        cube_count: boxes.iter().product::<usize>() * problem.outer_extent(),
    }
}

/// The partitioning of a plane for every box of the output, `microkernel`'s units taking
/// `blocks_per_plane` of them along the columns in turns.
fn placed_in_registers(
    problem: &ConvProblem,
    microkernel: &UnitRegistersMatmulMicrokernel,
    blocks_per_plane: usize,
    order: PlaneOrder,
) -> ConvPartitioning {
    let roles = problem.roles();
    let dimensions = roles.dimensions();
    let levels = microkernel
        .block_tiling()
        .units_distributed(dimensions.n, blocks_per_plane)
        .launch_planes(&roles.plane_dimensions().collect::<Vec<_>>(), order)
        .build();
    unit_blocks(problem, microkernel, levels)
}

/// The partitioning of a cube for every block slot and box of columns
/// ([`ConvPartitioning::block_slots`]).
fn placed_in_block_slots(
    problem: &ConvProblem,
    microkernel: &UnitRegistersMatmulMicrokernel,
    blocks_per_plane: usize,
    planes: MatmulPlaneLayout,
) -> ConvPartitioning {
    let roles = problem.roles();
    let dimensions = roles.dimensions();
    let (m, n) = (dimensions.m, dimensions.n);
    let cubes: Vec<_> = roles.free.across.into_iter().chain([n]).collect();
    let levels = microkernel
        .block_tiling()
        .units_distributed(n, blocks_per_plane)
        .planes(&[(m, planes.along_m.get()), (n, planes.along_n.get())])
        .cubes(&cubes)
        .build();
    unit_blocks(problem, microkernel, levels)
}

/// The partitioning of `levels` over `problem`, each unit owning a block of the output in
/// registers.
fn unit_blocks(
    problem: &ConvProblem,
    microkernel: &UnitRegistersMatmulMicrokernel,
    levels: Vec<Level>,
) -> ConvPartitioning {
    let roles = problem.roles();
    let dimensions = roles.dimensions();
    let block = microkernel.block();
    let [rows, columns, depth] = [block.rows, block.columns, block.depth].map(NonZeroUsize::get);
    let contracted_cells = roles
        .contracted
        .in_order()
        .map(|dimension| problem.extent(dimension))
        .product();
    let along = |dimension: Dimension| match dimensions.dim(dimension) {
        Some(MatmulDim::K) => depth,
        Some(MatmulDim::M) => rows,
        Some(MatmulDim::N) => columns,
        None => 1,
    };
    ConvPartitioning {
        partitioning: Partitioning::new(problem.space(), levels),
        runs: MatmulOperands {
            lhs: along(roles.inner.lhs),
            rhs: along(roles.inner.rhs),
            out: along(roles.inner.out),
        },
        block: ConvBlock {
            rows,
            across: 1,
            columns,
            depth,
        },
        storage: StageStorage::STRIDED,
        contracted_cells,
        rhs_block_count: 1,
    }
}
