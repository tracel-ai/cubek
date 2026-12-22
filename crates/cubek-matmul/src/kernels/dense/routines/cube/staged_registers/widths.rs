use crate::kernels::{MatmulPartitioning, MatmulRoutineProblem};
use cubecl::ir::{ElemType, UIntKind};
use cubecl::tile::Dimension;
use cubecl::tile::launch::{Decline, VectorRequirement, Vectorization};
use cubek_microkernel::matmul::cube::CubeStagedRegistersMatmulMicrokernel;
use cubek_microkernel::matmul::{MatmulLines, MatmulMicrokernel, MatmulOperand, MatmulOperands};
use cubek_std::Hardware;
use cubek_std::layout::BindingOrder;
use cubek_std::layout::stored::Packing;
use cubek_std::microkernel::Microkernel;

/// What a routine declines whose fill would read an input in lines holding part of a word: its rows
/// start partway into one, the problem's edge cuts one, or the other input's lines along `K` are
/// shorter than one.
pub const MATMUL_WORDS_SPLIT: Decline = Decline::Unserved {
    why: "a stage decoded out of words reads whole ones, which the rows of its input, the \
          problem's edge and the lines of the other input along K leave uncut",
};

/// What a routine declines whose fill would land runs of `K` no longer than the step its units
/// contract, each run then a window of its own, which the tile engine masks at no edge.
pub const MATMUL_RUNS_WITHIN_A_STEP: Decline = Decline::Unserved {
    why: "a stage filled in runs of K takes runs longer than a step of its units, which the rows \
          of the rhs and its edges leave whole",
};

/// The element of the words a fill decodes.
const WORD: ElemType = ElemType::UInt(UIntKind::U32);

/// The values one line of each operand of `problem` holds, as `microkernel` reads them placed by
/// `partitioning`: the widest its accesses, its buffer and the device admit, whole words where it
/// is decoded out of them.
///
/// # Errors
///
/// [`MATMUL_WORDS_SPLIT`], and [`MATMUL_RUNS_WITHIN_A_STEP`].
pub fn line_widths(
    hw: &Hardware,
    problem: &MatmulRoutineProblem,
    microkernel: &CubeStagedRegistersMatmulMicrokernel,
    partitioning: &MatmulPartitioning,
) -> Result<MatmulOperands<usize>, Decline> {
    let mut vectorization = Vectorization::new();
    microkernel.vectorize(&partitioning.cube_space(), &mut vectorization);
    let lines = Lines {
        problem,
        microkernel,
        partitioning,
    };
    for operand in MatmulOperand::ALL {
        lines.require_edges(operand, &mut vectorization);
        match problem.inputs.get(operand).packing() {
            Some(packing) => lines.require_words(operand, &packing, &mut vectorization),
            None => lines.require_values(operand, &mut vectorization),
        }
    }
    let widths = MatmulOperands::all(()).map(|operand, ()| {
        vectorization.width(operand, |operand| match lines.values_per_word(operand) {
            Some(values) => hw.vector_ceiling(WORD) * values,
            None => hw.vector_ceiling(problem.elements.get(operand)),
        })
    });
    let splits_a_word = |operand: MatmulOperand| {
        lines
            .values_per_word(operand)
            .is_some_and(|values| !widths.get(operand).is_multiple_of(values))
    };
    if MatmulOperand::INPUTS.into_iter().any(splits_a_word) {
        return Err(MATMUL_WORDS_SPLIT);
    }
    if lines.run_along_k(MatmulOperand::Rhs) && widths.rhs <= microkernel.step_depth() {
        return Err(MATMUL_RUNS_WITHIN_A_STEP);
    }
    Ok(widths)
}

/// What decides the lines a launch binds its operands in.
struct Lines<'a> {
    problem: &'a MatmulRoutineProblem,
    microkernel: &'a CubeStagedRegistersMatmulMicrokernel,
    partitioning: &'a MatmulPartitioning,
}

impl Lines<'_> {
    /// Values one word of `operand` holds, where its fill decodes it out of words.
    fn values_per_word(&self, operand: MatmulOperand) -> Option<usize> {
        let packed = self
            .problem
            .inputs
            .get(operand)
            .packing()
            .map(|packing| packing.scheme.num_quants());
        let float = (self.microkernel.statement().lines.get(operand) != MatmulLines::AsStored)
            .then(|| WORD.size() / self.problem.elements.get(operand).size());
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
        let placed_along_a_line = (self.problem.placements().get_ref(operand).as_ref())
            .is_some_and(|placement| placement.indexing().dimension() == lined);
        if placed_along_a_line {
            vectorization.require(VectorRequirement::Elementwise { operand });
        }
        let start_words = self.problem.start_bytes.get(operand) as usize / WORD.size();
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
        self.problem.require_read(operand, orders, vectorization);
    }
}
