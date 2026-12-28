//! Read-only tiled contraction view ([`TiledView`]) over a [`TiledContractProblem`].

use cubecl::tile::launch::Decline;
use cubecl::tile::space::{ComputeScope, CubeOrder, PlaneOrder};
use cubecl::tile::{Dimension, Levels, Partitioning, Space};
use cubek_microkernel::matmul::{
    MatmulBlocks, MatmulDestination, MatmulLayout, MatmulOperands, MatmulReading, MatmulRows,
    MatmulRowsKind, MatmulWorkItem,
};
use cubek_std::Hardware;
use cubek_std::layout::stored::Operand;
use cubek_std::matmul_dimensions::{K, M, N, S};
use cubek_std::microkernel::OperandSource;

use super::specs::{
    MATMUL_GROUPED_ROWS_BUFFER_ONLY, MATMUL_PACKED_BLOCKS_DISAGREE,
    MATMUL_WHOLE_ROWS_BATCHES_UNMERGED, MATMUL_WHOLE_ROWS_RHS_LAYOUT_UNSUPPORTED,
    MATMUL_WHOLE_ROWS_WEIGHT_PER_BATCH, TiledContractProblem, TiledIndex,
};
use super::tiled_partitioning::TiledPartitioning;

/// Read-only view of a [`TiledContractProblem`] under a [`MatmulRowsKind`].
#[derive(Debug, Clone, Copy)]
pub struct TiledView<'a> {
    problem: &'a TiledContractProblem,
    rows_kind: MatmulRowsKind,
}

impl<'a> TiledView<'a> {
    /// Creates a view over `problem` under `rows_kind`, enforcing cross-operand block agreement,
    /// grouped-rows buffer exclusivity, and whole-rows layout/batch constraints.
    ///
    /// # Errors
    ///
    /// Returns [`MATMUL_PACKED_BLOCKS_DISAGREE`], [`MATMUL_GROUPED_ROWS_BUFFER_ONLY`],
    /// [`MATMUL_WHOLE_ROWS_RHS_LAYOUT_UNSUPPORTED`], [`MATMUL_WHOLE_ROWS_WEIGHT_PER_BATCH`], or
    /// [`MATMUL_WHOLE_ROWS_BATCHES_UNMERGED`] when invariants are violated.
    pub fn new(
        problem: &'a TiledContractProblem,
        rows_kind: MatmulRowsKind,
    ) -> Result<Self, Decline> {
        if let MatmulOperands {
            lhs: Some(lhs),
            rhs: Some(rhs),
            ..
        } = problem.packings()
            && let (Some(lhs_g), Some(rhs_g)) = (
                lhs.operand.grouping(K, problem.k),
                rhs.operand.grouping(K, problem.k),
            )
            && lhs_g != rhs_g
        {
            return Err(MATMUL_PACKED_BLOCKS_DISAGREE);
        }
        if problem.grouped_rows().is_some() && problem.destination != MatmulDestination::Buffer {
            return Err(MATMUL_GROUPED_ROWS_BUFFER_ONLY);
        }
        if rows_kind == MatmulRowsKind::Whole {
            if problem.layouts.rhs == MatmulLayout::Strided {
                return Err(MATMUL_WHOLE_ROWS_RHS_LAYOUT_UNSUPPORTED);
            }
            if problem.batches_held.rhs > 1 {
                return Err(MATMUL_WHOLE_ROWS_WEIGHT_PER_BATCH);
            }
            let batches: usize = problem.batches.iter().map(|&(_, ext)| ext).product();
            let merges = problem.batches_held.lhs == batches && problem.batches_held.out == batches;
            if problem.index.is_none() && !merges {
                return Err(MATMUL_WHOLE_ROWS_BATCHES_UNMERGED);
            }
        }
        Ok(Self { problem, rows_kind })
    }

    /// Returns the row count held by a work item.
    pub fn rows(&self) -> usize {
        self.read_rows().0
    }

    /// Returns the block-split specification when any operand is packed.
    pub fn blocks(&self) -> Option<MatmulBlocks> {
        self.problem.is_packed().then(|| MatmulBlocks {
            packings: self.problem.packings(),
            m: self.rows(),
            n: self.problem.n,
            k: self.problem.k,
        })
    }

    /// Builds the [`MatmulWorkItem`] handed to matmul microkernels.
    pub fn work_item(&self) -> MatmulWorkItem {
        let (_, work_item_rows) = self.read_rows();
        let reading = match self.problem.index.is_some() {
            true => MatmulReading::AsStored,
            false => self.problem.reading,
        };
        MatmulWorkItem {
            reading,
            elements: self.problem.elements,
            sum: self.problem.sum(),
            layouts: self.problem.layouts,
            dimensions: self.problem.dimensions(),
            blocks: self.blocks(),
            rows: work_item_rows,
            destination: self.problem.destination,
            sources: MatmulOperands::all(OperandSource::Direct),
        }
    }

    /// Checks that packed operand reads divide the product cleanly on `hw`.
    ///
    /// # Errors
    ///
    /// Propagates packed-read closure declines from `MatmulOperands::check_reads`.
    pub fn check_reads(&self, hw: &Hardware) -> Result<(), Decline> {
        let operands = self.problem.inputs.map(|_, input| input.operand);
        if operands == MatmulOperands::all(Operand::plain()) {
            return Ok(());
        }
        operands.check_reads(hw, &self.problem.elements, self.problem.n, self.problem.k)
    }

    /// Builds the concrete coordinate [`Space`] partitioned by this view.
    pub fn space(&self) -> Space {
        let extents = [(M, self.rows()), (N, self.problem.n), (K, self.problem.k)];
        let roles = self.problem.roles.count();
        let product: Vec<(Dimension, usize)> = [M, N, K]
            .into_iter()
            .zip(extents)
            .flat_map(|(dimension, extent)| {
                let stated = match self.blocks() {
                    None => vec![extent],
                    Some(blocks) => blocks.dimensions(dimension).to_vec(),
                };
                let role_dim = (dimension == N && roles > 1).then_some((S, roles));
                role_dim.into_iter().chain(stated)
            })
            .collect();
        let indexed = self.problem.index.and_then(TiledIndex::dimension);
        Space::new(
            &[
                self.distributed_batches(),
                product,
                indexed.into_iter().collect(),
            ]
            .concat(),
        )
    }

    /// Returns the batch dimensions distributed over cubes/planes.
    pub fn distributed_batch_dimensions(&self) -> Vec<Dimension> {
        self.distributed_batches()
            .into_iter()
            .map(|(dim, _)| dim)
            .collect()
    }

    /// Partitions the view with `inside` a cube's box, cubes cutting `dimensions` in `order`.
    pub fn partitioning(
        &self,
        inside: Levels,
        dimensions: &[Dimension],
        order: CubeOrder,
    ) -> TiledPartitioning {
        let uncut = self.uncut(dimensions);
        let distributed_batch_dimensions = self.distributed_batch_dimensions();
        let levels = inside
            .cubes(&uncut)
            .ordered(order)
            .batches(&distributed_batch_dimensions)
            .build();
        let partitioning = Partitioning::new(self.space(), levels);
        let cube = self.one_slab(partitioning.box_of(ComputeScope::Cube));
        self.with_grouped_rows(TiledPartitioning::new(
            partitioning,
            cube,
            distributed_batch_dimensions,
            self.rows_kind,
        ))
    }

    /// Partitions the view with `cubes` persistent cubes sharing whole boxes along `dimensions`.
    pub fn persistent_partitioning(
        &self,
        inside: Levels,
        dimensions: &[Dimension],
        cubes: core::num::NonZeroUsize,
    ) -> TiledPartitioning {
        let distributed_batch_dimensions = self.distributed_batch_dimensions();
        let levels = inside.cubes(dimensions).shared_by(cubes.get()).build();
        let partitioning = Partitioning::new(self.space(), levels);
        let cube = self.one_slab(partitioning.box_of(ComputeScope::Cube));
        TiledPartitioning::new(
            partitioning,
            cube,
            distributed_batch_dimensions,
            self.rows_kind,
        )
    }

    /// Partitions the view with launch planes cutting `dimensions` in `order`.
    pub fn plane_partitioning(
        &self,
        inside: Levels,
        dimensions: &[Dimension],
        order: PlaneOrder,
    ) -> TiledPartitioning {
        let uncut = self.uncut(dimensions);
        let distributed_batch_dimensions = self.distributed_batch_dimensions();
        let levels = inside
            .launch_planes(
                &[&uncut[..], &distributed_batch_dimensions].concat(),
                order.clone(),
            )
            .build();
        self.with_grouped_rows(TiledPartitioning::of_launch_planes(
            Partitioning::new(self.space(), levels),
            &order,
            distributed_batch_dimensions,
            self.rows_kind,
        ))
    }

    /// Partitions the view with `cubes` cubes sharing every box's `K` walk end-to-end.
    pub fn shared_partitioning(
        &self,
        inside: Levels,
        dimensions: &[Dimension],
        cubes: core::num::NonZeroUsize,
    ) -> TiledPartitioning {
        let distributed_batch_dimensions = self.distributed_batch_dimensions();
        let levels = inside
            .cubes(dimensions)
            .shared_by(cubes.get())
            .batches(&distributed_batch_dimensions)
            .build();
        TiledPartitioning::of_cubes(
            Partitioning::new(self.space(), levels),
            distributed_batch_dimensions,
            self.rows_kind,
        )
    }
}

impl<'a> TiledView<'a> {
    fn read_rows(&self) -> (usize, MatmulRows) {
        let whole = |rows: usize| {
            let held = match rows {
                0 => 0,
                r => r.next_power_of_two(),
            };
            (rows, MatmulRows::Whole(held))
        };
        match (self.rows_kind, self.problem.index) {
            (MatmulRowsKind::Whole, None) => {
                let batch_prod: usize = self.problem.batches.iter().map(|&(_, ext)| ext).product();
                whole(self.problem.stated_rows * batch_prod)
            }
            (MatmulRowsKind::Whole, Some(_)) => whole(self.problem.stated_rows),
            (MatmulRowsKind::Tiled, _) => (self.problem.stated_rows, MatmulRows::Tiled),
        }
    }

    fn distributed_batches(&self) -> Vec<(Dimension, usize)> {
        match (self.rows_kind, self.problem.index) {
            (_, Some(_)) => self.problem.batches.clone(),
            (MatmulRowsKind::Whole, None) => Vec::new(),
            (MatmulRowsKind::Tiled, None) => self
                .problem
                .batches
                .iter()
                .copied()
                .filter(|&(_, ext)| ext > 1)
                .collect(),
        }
    }

    fn uncut(&self, dimensions: &[Dimension]) -> Vec<Dimension> {
        let grouped = self.problem.grouped_rows();
        dimensions
            .iter()
            .copied()
            .filter(|&dim| Some(dim) != grouped)
            .collect()
    }

    fn with_grouped_rows(&self, partitioning: TiledPartitioning) -> TiledPartitioning {
        match self.problem.grouped_rows() {
            Some(rows) => partitioning.with_grouped_rows(rows),
            None => partitioning,
        }
    }

    fn one_slab(&self, tile: Space) -> Space {
        match self.problem.index.and_then(TiledIndex::dimension) {
            Some((stacked, _)) => Space::new(
                &tile
                    .extents()
                    .map(|(dim, ext)| (dim, if dim == stacked { 1 } else { ext }))
                    .collect::<Vec<_>>(),
            ),
            None => tile,
        }
    }
}
