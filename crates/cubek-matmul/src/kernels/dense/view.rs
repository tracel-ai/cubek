use crate::kernels::{
    MATMUL_GROUPED_ROWS_BUFFER_ONLY, MATMUL_WHOLE_ROWS_RHS_LAYOUT_UNSUPPORTED, MatmulRoutineProblem,
};
use cubecl::tile::launch::Decline;
use cubek_microkernel::matmul::{
    MatmulBlocks, MatmulDestination, MatmulLayout, MatmulOperands, MatmulRows, MatmulRowsKind,
    MatmulWorkItem,
};
use cubek_std::matmul_dimensions::K;
use cubek_std::microkernel::OperandSource;

/// What a launch holding every row whole declines whatever the device: an lhs or an output
/// that does not hold every batch, whose batches no merge makes rows of one matrix.
pub const MATMUL_WHOLE_ROWS_BATCHES_UNMERGED: Decline = Decline::Unserved {
    why: "a matmul holding every row whole merges an lhs's batches into rows, so it reads an lhs and an output holding every batch",
};

/// What a launch holding every row whole declines whatever the device: an rhs held per batch,
/// since such a launch reads one rhs matrix against every row, and none has a batch dimension to
/// step through several.
pub const MATMUL_WHOLE_ROWS_WEIGHT_PER_BATCH: Decline = Decline::Unserved {
    why: "a launch holding every row whole reads one rhs matrix against every row, so it reads no rhs held per batch",
};

/// What a launch declines whatever the device: two packed operands whose scales group `K` in
/// blocks of two lengths, so no one block-split space has both their blocks whole.
pub const MATMUL_PACKED_BLOCKS_DISAGREE: Decline = Decline::Unserved {
    why: "two packed operands are read in one block-split space, so their scales group k alike",
};

/// A [`MatmulRoutineProblem`] as a launch holding its rows as its [`MatmulRowsKind`] says reads
/// it: the rows tiled and the batches distributed over cubes, or every row whole, the batches
/// merged into the rows, since each of them reads the same rhs.
///
/// Against a packed operand, the launch reads the problem in block-split space
/// ([`blocks`](Self::blocks)): each of `m`, `n` and `k` the tiles its scales are constant inside
/// and the position within one.
///
/// It borrows the problem and adds only the reading, derived wherever a routine needs it and never
/// carried in a blueprint. [`rows`](Self::rows) is what the work item holds, and the one reading of
/// the rows to take: a problem read off a tuning key states one batch's rows in `stated_rows`
/// beside its batches, while one read off tensors that hold every row whole states them all there,
/// its batches already merged.
#[derive(Debug, Clone, Copy)]
pub struct MatmulView<'a> {
    problem: &'a MatmulRoutineProblem,
    rows_kind: MatmulRowsKind,
}

impl<'a> MatmulView<'a> {
    /// `problem` as a launch holding its rows as `rows_kind` says reads it.
    ///
    /// # Errors
    ///
    /// [`MATMUL_PACKED_BLOCKS_DISAGREE`], for two packed operands whose scales cut `K` apart.
    /// Where every row is held whole: [`MATMUL_WHOLE_ROWS_RHS_LAYOUT_UNSUPPORTED`], for a
    /// rhs lined along neither dimension; [`MATMUL_WHOLE_ROWS_WEIGHT_PER_BATCH`], for one held per
    /// batch; [`MATMUL_WHOLE_ROWS_BATCHES_UNMERGED`], for an lhs or an output that does not
    /// hold every batch, unless a table is read per batch, which keeps the batches apart.
    /// [`MATMUL_GROUPED_ROWS_BUFFER_ONLY`], for grouped rows written anywhere but a buffer.
    pub fn new(
        problem: &'a MatmulRoutineProblem,
        rows_kind: MatmulRowsKind,
    ) -> Result<Self, Decline> {
        if let MatmulOperands {
            lhs: Some(lhs),
            rhs: Some(rhs),
            ..
        } = problem.packings()
            && let (Some(lhs), Some(rhs)) = (
                lhs.operand.grouping(K, problem.k),
                rhs.operand.grouping(K, problem.k),
            )
            && lhs != rhs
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
            let batches: usize = problem.batches.iter().product();
            let merges = problem.batches_held.lhs == batches && problem.batches_held.out == batches;
            if problem.index.is_none() && !merges {
                return Err(MATMUL_WHOLE_ROWS_BATCHES_UNMERGED);
            }
        }
        Ok(Self { problem, rows_kind })
    }

    /// The rows a work item holds: every row, the batches merged in, or one batch's.
    pub fn rows(&self) -> usize {
        self.read().rows
    }

    /// What every microkernel is handed, summing in the problem's
    /// [`sum`](MatmulRoutineProblem::sum): its rows held whole, every one, or tiled. Against a
    /// packed operand, the operands' blocks ([`MatmulBlocks`]), over the dimensions inside a block.
    /// Input rounding follows `self.problem.reading` (disabled under a table).
    pub fn work_item(&self) -> MatmulWorkItem {
        let blocks = self.blocks();
        MatmulWorkItem {
            reading: self
                .problem
                .reading
                .for_microkernel(self.problem.index.is_some()),
            elements: self.problem.elements,
            sum: self.problem.sum(),
            layouts: self.problem.layouts,
            dimensions: self.problem.dimensions(),
            blocks,
            rows: self.read().work_item_rows,
            destination: self.problem.destination,
            sources: MatmulOperands::all(OperandSource::Direct),
        }
    }

    /// The block-split space packed operands put the product in, the rows those a work item
    /// holds; none where every operand is float.
    pub fn blocks(&self) -> Option<MatmulBlocks> {
        let packed = self.problem.packings() != MatmulOperands::all(None);
        packed.then(|| MatmulBlocks {
            packings: self.problem.packings(),
            m: self.rows(),
            n: self.problem.n,
            k: self.problem.k,
        })
    }

    /// The problem's rows as the view's kind reads them: those a work item holds and those its
    /// microkernel is told.
    fn read(&self) -> RowsReading {
        match (self.rows_kind, self.problem.index) {
            (MatmulRowsKind::Whole, None) => self.read_merged(),
            (MatmulRowsKind::Whole, Some(_)) => self.read_per_batch(),
            (MatmulRowsKind::Tiled, _) => self.read_tiled(),
        }
    }

    /// Every row of one batch held whole, each batch handed to the cubes: a table read per batch
    /// tells the batches apart, so none merges into another's rows.
    fn read_per_batch(&self) -> RowsReading {
        RowsReading::whole(self.problem.stated_rows)
    }

    /// Every row held whole: the batches merged into the rows, and none left for the cubes.
    fn read_merged(&self) -> RowsReading {
        RowsReading::whole(
            self.problem.stated_rows * self.problem.batches.iter().product::<usize>(),
        )
    }

    /// The rows tiled: one batch's rows, and each batch longer than one handed to the cubes.
    fn read_tiled(&self) -> RowsReading {
        RowsReading {
            rows: self.problem.stated_rows,
            work_item_rows: MatmulRows::Tiled,
        }
    }
}

/// What a launch reads of a problem's rows: the rows a work item holds, every one with the batches
/// merged in or one batch's, and the rows the microkernel is told it holds.
struct RowsReading {
    rows: usize,
    work_item_rows: MatmulRows,
}

impl RowsReading {
    /// `rows` held whole: a work item holds the power of two at or above them, so every count in
    /// one such bucket lays the microkernel out alike, is served or declined alike, and runs the
    /// one kernel, the rows past the product's masked. No rows hold none, which every
    /// microkernel declines.
    fn whole(rows: usize) -> Self {
        let held = match rows {
            0 => 0,
            rows => rows.next_power_of_two(),
        };
        Self {
            rows,
            work_item_rows: MatmulRows::Whole(held),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{MatmulBatching, MatmulKey, OperandKey};
    use crate::kernels::{MatmulIndex, SlabRows};
    use cubecl::ir::{ElemType, FloatKind};
    use cubek_std::matmul_dimensions::N;

    fn key(batch: usize, batching: MatmulBatching) -> MatmulKey {
        MatmulKey::dense(
            ElemType::Float(FloatKind::F16),
            2,
            48,
            64,
            batch,
            OperandKey::float(Some(K), MatmulBatching::Batched),
            OperandKey::float(Some(N), batching),
        )
    }

    /// Batches that share the rhs merge into its rows where every row is held whole; batches
    /// that each hold one are no matrix such a launch reads, and a single batch is the same product
    /// either way. Tiled, the rows stay one batch's.
    #[test]
    fn only_a_shared_rhs_merges_its_batches_into_rows() {
        let rows = |batch, batching, rows_kind| {
            let problem = key(batch, batching).to_float_problem();
            MatmulView::new(&problem, rows_kind).map(|view| view.rows())
        };
        assert_eq!(
            rows(4, MatmulBatching::Shared, MatmulRowsKind::Whole),
            Ok(8)
        );
        assert_eq!(
            rows(4, MatmulBatching::Shared, MatmulRowsKind::Tiled),
            Ok(2)
        );
        assert_eq!(
            rows(4, MatmulBatching::Batched, MatmulRowsKind::Whole),
            Err(MATMUL_WHOLE_ROWS_WEIGHT_PER_BATCH)
        );
        assert_eq!(
            rows(1, MatmulBatching::Batched, MatmulRowsKind::Whole),
            rows(1, MatmulBatching::Shared, MatmulRowsKind::Whole)
        );
    }

    /// An lhs broadcast along the batches holds fewer rows than the output, so no merge
    /// makes them one matrix of rows; tiled, the batch is a grid dimension and nothing merges.
    #[test]
    fn a_broadcast_lhs_does_not_merge() {
        let problem = key(4, MatmulBatching::Shared).to_float_problem();
        let broadcast = MatmulRoutineProblem {
            batches_held: MatmulOperands {
                lhs: 1,
                ..problem.batches_held
            },
            ..problem
        };
        assert_eq!(
            MatmulView::new(&broadcast, MatmulRowsKind::Whole).map(|view| view.rows()),
            Err(MATMUL_WHOLE_ROWS_BATCHES_UNMERGED)
        );
        assert!(MatmulView::new(&broadcast, MatmulRowsKind::Tiled).is_ok());
    }

    /// A routed product: 5 tokens, each routed to 3 of 4 slabs, batches `[5, 3]` of one row, the
    /// lhs broadcast along the picks.
    fn routed() -> MatmulRoutineProblem {
        let problem = MatmulRoutineProblem::dense(1, 48, 64, ElemType::Float(FloatKind::F16));
        MatmulRoutineProblem {
            batches: vec![5, 3],
            batches_held: MatmulOperands {
                lhs: 5,
                rhs: 1,
                out: 15,
            },
            index: Some(MatmulIndex::Slab {
                slabs: 4,
                rows: SlabRows::PerBatch,
            }),
            ..problem
        }
    }

    /// Under a table, a launch holding rows whole keeps each batch's row apart instead of merging
    /// the batches into rows, so a broadcast lhs is no decline, and the rows are one batch's.
    #[test]
    fn a_table_keeps_the_batches_apart_where_rows_are_held_whole() {
        let problem = routed();
        let view = MatmulView::new(&problem, MatmulRowsKind::Whole).expect("a table keeps batches");
        assert_eq!(view.rows(), 1);
        assert_eq!(view.work_item().rows, MatmulRows::Whole(1));
    }
}
