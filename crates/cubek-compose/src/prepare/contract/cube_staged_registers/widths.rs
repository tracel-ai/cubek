use cubecl::tile::Dimension;
use cubecl::tile::launch::{Decline, VectorRequirement, Vectorization};
use cubek_microkernel::matmul::cube::CubeStagedRegistersMatmulMicrokernel;
use cubek_microkernel::matmul::{MatmulLines, MatmulMicrokernel, MatmulOperand, MatmulOperands};
use cubek_std::Hardware;
use cubek_std::layout::BindingOrder;
use cubek_std::layout::stored::Packing;
use cubek_std::microkernel::Microkernel;

use crate::prepare::contract::cube_staged::CubeStagedContractPreparer;
use crate::prepare::contract::specs::{PACKED_WORD, TiledContractProblem};
use crate::prepare::contract::tiled_partitioning::TiledPartitioning;

/// Declined when a fill would read an input in lines holding part of a word: its rows
/// start partway into one, the problem's edge cuts one, or the other input's lines along `K` are
/// shorter than one.
pub const MATMUL_WORDS_SPLIT: Decline = Decline::Unserved {
    why: "a stage decoded out of words reads whole ones, which the rows of its input, the \
          problem's edge and the lines of the other input along K leave uncut",
};

/// Declined when a fill would land runs of `K` no longer than the step its units
/// contract, each run then a window of its own, which the tile engine masks at no edge.
pub const MATMUL_RUNS_WITHIN_A_STEP: Decline = Decline::Unserved {
    why: "a stage filled in runs of K takes runs longer than a step of its units, which the rows \
          of the rhs and its edges leave whole",
};

/// Settles how many values one line of each operand holds, as a microkernel placed by a
/// partitioning reads it.
pub struct LineWidthResolver<'a> {
    problem: &'a TiledContractProblem,
    microkernel: &'a CubeStagedRegistersMatmulMicrokernel,
    partitioning: &'a TiledPartitioning,
}

impl<'a> LineWidthResolver<'a> {
    pub const fn new(
        problem: &'a TiledContractProblem,
        microkernel: &'a CubeStagedRegistersMatmulMicrokernel,
        partitioning: &'a TiledPartitioning,
    ) -> Self {
        Self {
            problem,
            microkernel,
            partitioning,
        }
    }

    /// The widest lines the accesses, the buffers and `hw` admit, whole words where an operand is
    /// decoded out of them.
    ///
    /// # Errors
    ///
    /// [`MATMUL_WORDS_SPLIT`], and [`MATMUL_RUNS_WITHIN_A_STEP`].
    pub fn resolve(&self, hw: &Hardware) -> Result<MatmulOperands<usize>, Decline> {
        let mut vectorization = Vectorization::new();
        self.microkernel
            .vectorize(&self.partitioning.cube_space(), &mut vectorization);
        for operand in MatmulOperand::ALL {
            self.require_edges(operand, &mut vectorization);
            match self.problem.input_packing(operand) {
                Some(packing) => self.require_words(operand, &packing, &mut vectorization),
                None => self.require_values(operand, &mut vectorization),
            }
        }
        let widths = MatmulOperands::all(()).map(|operand, ()| {
            vectorization.width(operand, |operand| match self.values_per_word(operand) {
                Some(values) => hw.vector_ceiling(PACKED_WORD) * values,
                None => hw.vector_ceiling(self.problem.elements.get(operand)),
            })
        });
        let splits_a_word = |operand: MatmulOperand| {
            self.values_per_word(operand)
                .is_some_and(|values| !widths.get(operand).is_multiple_of(values))
        };
        if MatmulOperand::INPUTS.into_iter().any(splits_a_word) {
            return Err(MATMUL_WORDS_SPLIT);
        }
        if self.run_along_k(MatmulOperand::Rhs) && widths.rhs <= self.microkernel.step_depth() {
            return Err(MATMUL_RUNS_WITHIN_A_STEP);
        }
        Ok(widths)
    }
}

impl LineWidthResolver<'_> {
    /// Values one word of `operand` holds, where its fill decodes it out of words.
    fn values_per_word(&self, operand: MatmulOperand) -> Option<usize> {
        let packed = self
            .problem
            .input_packing(operand)
            .map(|packing| packing.scheme.num_quants());
        let float = (self.microkernel.statement().lines.get(operand) != MatmulLines::AsStored)
            .then(|| PACKED_WORD.size() / self.problem.elements.get(operand).size());
        packed.or(float)
    }

    /// Whether the lines of `operand` run along `K` whichever dimension it is bound innermost
    /// along.
    fn run_along_k(&self, operand: MatmulOperand) -> bool {
        self.microkernel.statement().lines.get(operand) == MatmulLines::WordsAlongK
    }

    /// A line is masked whole at an edge the tiles overhang, along the innermost coordinate of its
    /// binding and along its own, and a run of `K` is one of the whole ones `K` is stated in.
    fn require_edges(
        &self,
        operand: MatmulOperand,
        vectorization: &mut Vectorization<MatmulOperand>,
    ) {
        let dimensions = self.problem.dimensions();
        let innermost = self.microkernel.statement().orders.innermost(operand);
        let along = [innermost, self.microkernel.lined_along(operand)];
        for dimension in along.map(|dim| dimensions.of(dim)) {
            let whole = self.run_along_k(operand) && dimension == dimensions.k;
            if whole || self.partitioning.overhangs(dimension) {
                vectorization.require(self.masked(operand, dimension));
            }
        }
    }

    fn masked(
        &self,
        operand: MatmulOperand,
        dimension: Dimension,
    ) -> VectorRequirement<MatmulOperand> {
        VectorRequirement::masked(operand, self.partitioning.space(), dimension)
    }

    /// What packed `operand` asks of its lines: to start where its view does, and to be a read of
    /// its tiles where it is stored in tile order.
    fn require_words(
        &self,
        operand: MatmulOperand,
        packing: &Packing,
        vectorization: &mut Vectorization<MatmulOperand>,
    ) {
        let lined = self
            .problem
            .dimensions()
            .of(self.microkernel.lined_along(operand));
        let placed_along_a_line = self.problem.index.is_some_and(|index| {
            let rows = self.problem.dimensions().m;
            index.indexed_dimensions(rows).get(operand) == Some(lined)
        });
        if placed_along_a_line {
            vectorization.require(VectorRequirement::Elementwise { operand });
        }
        let start_words = self.problem.start_bytes.get(operand) as usize / PACKED_WORD.size();
        if start_words > 0 {
            vectorization.require(VectorRequirement::Access {
                operand,
                elements: start_words * packing.scheme.num_quants(),
            });
        }
        if packing.operand.tile_order().is_some() {
            vectorization.require(VectorRequirement::Access {
                operand,
                elements: packing.operand.read_values(),
            });
        }
    }

    /// What `operand` asks of lines of its own values: the alignment of its rows, in the order the
    /// lines run, and of its start.
    fn require_values(
        &self,
        operand: MatmulOperand,
        vectorization: &mut Vectorization<MatmulOperand>,
    ) {
        let statement = self.microkernel.statement();
        let orders = match self.run_along_k(operand) {
            true => statement.orders.with(operand, BindingOrder::InBufferOrder),
            false => statement.orders,
        };
        CubeStagedContractPreparer::require_read(self.problem, operand, orders, vectorization);
    }
}
