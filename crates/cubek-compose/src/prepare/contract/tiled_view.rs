//! Read-only tiled contraction view ([`TiledView`]) over a [`TiledContractProblem`].

use cubecl::tile::launch::Decline;
use cubecl::tile::space::{ComputeScope, CubeOrder, PlaneOrder};
use cubecl::tile::{Dimension, Levels, Partitioning, Space};
use cubek_microkernel::matmul::{
    MatmulBlocks, MatmulDestination, MatmulOperands, MatmulReading, MatmulRows, MatmulRowsKind,
    MatmulWorkItem,
};
use cubek_std::Hardware;
use cubek_std::layout::stored::Operand;
use cubek_std::matmul_dimensions::{K, M, N, S};
use cubek_std::microkernel::OperandSource;

use super::specs::{
    MATMUL_GROUPED_ROWS_BUFFER_ONLY, MATMUL_PACKED_BLOCKS_DISAGREE, TiledContractProblem,
    TiledIndex,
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
            problem.check_whole_rows()?;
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
        let reading = self
            .problem
            .index
            .map_or(self.problem.reading, |_| MatmulReading::AsStored);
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

    /// Checks that this view distributes no batch dimensions across cubes or planes.
    ///
    /// # Errors
    ///
    /// Returns `decline` when at least one batch dimension is distributed.
    pub fn check_unbatched(&self, decline: Decline) -> Result<(), Decline> {
        let batched = match (self.rows_kind, self.problem.index) {
            (_, Some(_)) => !self.problem.batches.is_empty(),
            (MatmulRowsKind::Whole, None) => false,
            (MatmulRowsKind::Tiled, None) => self.problem.batches.iter().any(|&(_, ext)| ext > 1),
        };
        if batched {
            return Err(decline);
        }
        Ok(())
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
        if let Some(rows) = self.problem.grouped_rows() {
            return partitioning.with_grouped_rows(rows);
        }
        partitioning
    }

    fn one_slab(&self, tile: Space) -> Space {
        if let Some((stacked, _)) = self.problem.index.and_then(TiledIndex::dimension) {
            return TiledPartitioning::replace_extent(&tile, stacked, 1);
        }
        tile
    }
}

#[cfg(test)]
mod tests {
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::layout::ElemAlignment;
    use cubek_microkernel::matmul::MatmulLayout;
    use cubek_std::layout::ColumnRoles;
    use cubek_std::layout::stored::StoredInput;
    use cubek_std::matmul_dimensions::{EXPERT, batch_dimension};
    use cubek_std::operand::InlineDims;

    use super::*;
    use crate::prepare::contract::specs::TiledSlabRows;

    /// An f16 `m × 48 × 64` product over `batches`, which share its rhs.
    fn problem(m: usize, batches: &[usize]) -> TiledContractProblem {
        let elem = ElemType::Float(FloatKind::F16);
        let count: usize = batches.iter().product();
        TiledContractProblem {
            batches: batches
                .iter()
                .enumerate()
                .map(|(index, &extent)| (batch_dimension(index), extent))
                .collect(),
            stated_rows: m,
            n: 48,
            k: 64,
            elements: MatmulOperands::all(elem),
            sum_elem: ElemType::Float(FloatKind::F32),
            batches_held: MatmulOperands {
                lhs: count,
                rhs: 1,
                out: count,
            },
            elem_alignments: MatmulOperands::all(ElemAlignment::ONE),
            buffer_alignments: MatmulOperands::all(ElemAlignment::ONE),
            start_bytes: MatmulOperands::all(0),
            layouts: MatmulOperands::all(MatmulLayout::Row),
            stored_tiles: MatmulOperands::all(None),
            destination: MatmulDestination::Buffer,
            inputs: MatmulOperands::all(StoredInput::plain(elem)),
            index: None,
            roles: ColumnRoles::Single,
            reading: MatmulReading::AsStored,
            static_dims: InlineDims::default(),
            epilogue: None,
        }
    }

    /// `problem` with a table picking one of 4 slabs for each batch's rows.
    fn routed(problem: TiledContractProblem) -> TiledContractProblem {
        TiledContractProblem {
            index: Some(TiledIndex::Slab {
                slab_dim: EXPERT,
                slabs: 4,
                rows: TiledSlabRows::PerBatch,
            }),
            ..problem
        }
    }

    /// A launch holding every row whole compiles the rows its work item holds in and reads the
    /// rest at launch; a tiled one reads every extent at launch, its batch included.
    #[test]
    fn a_kernel_frees_the_extents_its_rows_kind_leaves_to_the_launch() {
        let problem = problem(2, &[4]);
        let kernel = |rows_kind| {
            TiledView::new(&problem, rows_kind)
                .expect("a shared rhs merges")
                .partitioning(
                    Levels::leaf(&[(M, 2), (N, 16), (K, 16)]),
                    &[M, N],
                    CubeOrder::RowMajor,
                )
                .kernel_compiling(&[])
        };
        let whole = kernel(MatmulRowsKind::Whole);
        assert!(!whole.space().is_dynamic(M));
        assert!(whole.space().is_dynamic(N) && whole.space().is_dynamic(K));
        let tiled = kernel(MatmulRowsKind::Tiled);
        assert!(
            [M, N, K, batch_dimension(0)]
                .into_iter()
                .all(|dimension| tiled.space().is_dynamic(dimension))
        );
    }

    /// Every row count one power of two holds runs one kernel holding its rows whole, and a count
    /// past it another: the work item holds the power of two, and the kernel compiles it in.
    #[test]
    fn whole_rows_of_one_power_of_two_compile_one_kernel() {
        let kernel = |m| {
            let problem = problem(m, &[1]);
            let view = TiledView::new(&problem, MatmulRowsKind::Whole).expect("one batch merges");
            let MatmulRows::Whole(held) = view.work_item().rows else {
                unreachable!("a launch holding every row whole holds a count of them")
            };
            view.partitioning(
                Levels::leaf(&[(M, held), (N, 16), (K, 16)]),
                &[M, N],
                CubeOrder::RowMajor,
            )
            .kernel_compiling(&[])
        };
        assert_eq!(kernel(5), kernel(8));
        assert_ne!(kernel(8), kernel(9));
    }

    /// A cube's box spans one slab of the stack, the one its entry names, though no level cuts
    /// the slabs: what its stage is sized for.
    #[test]
    fn a_cube_holds_one_slab() {
        let problem = routed(problem(64, &[5, 3]));
        let view = TiledView::new(&problem, MatmulRowsKind::Tiled).unwrap();
        let partitioning = view.partitioning(
            Levels::leaf(&[(M, 16), (N, 16), (K, 16)]),
            &[M, N],
            CubeOrder::RowMajor,
        );
        assert_eq!(view.space().extent(EXPERT), 4);
        assert_eq!(partitioning.cube_space().extent(EXPERT), 1);
    }

    /// Every batch is handed to the cubes, one of a single batch too, since the table's dims are
    /// the batches; the stack's slabs are in the space beside the product, for an entry to pick.
    #[test]
    fn a_table_puts_every_batch_and_the_stack_in_the_space() {
        let problem = routed(problem(1, &[5, 1]));
        for rows_kind in [MatmulRowsKind::Whole, MatmulRowsKind::Tiled] {
            let space = TiledView::new(&problem, rows_kind).unwrap().space();
            let [first, second] = [batch_dimension(0), batch_dimension(1)];
            assert_eq!(
                [first, second, M, N, K, EXPERT].map(|dimension| space.extent(dimension)),
                [5, 1, 1, 48, 64, 4],
                "{rows_kind:?}"
            );
        }
    }
}
