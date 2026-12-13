//! The problem a routine computes.

use cubecl::ir::ElemType;
use cubecl::tile::Space;
use cubecl::tile::launch::{VectorRequirement, Vectorization};
use cubecl::tile::layout::ElemAlignment;
use cubecl::tune::Work;
use cubek_microkernel::row_store::RowStore;
use cubek_microkernel::swiglu::{H, R, SwigluOperand, SwigluOperands, SwigluWorkItem};
use cubek_std::Hardware;
use cubek_std::microkernel::{CubeStaging, GlobalStream};
use cubek_std::routine::EstimatedProblem;

/// `out[r] = silu(gate[r]) ⊙ up[r]` over `rows` rows of `dim` elements, the gate and the up the
/// two halves of each fused row, as the host describes it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SwigluRoutineProblem {
    pub rows: usize,
    /// The width of a half, which the output takes.
    pub dim: usize,
    /// The element every operand is stored in.
    pub element: ElemType,
    /// The alignment of each operand's buffer in elements, over the dimensions this kind names.
    pub elem_alignments: SwigluOperands<ElemAlignment>,
    /// Bytes each operand's view starts past its buffer's own start.
    pub start_bytes: SwigluOperands<u64>,
    /// How the output's rows are stored.
    pub store: RowStore,
}

impl SwigluRoutineProblem {
    /// Whether the problem has no element to gate: no rows, or rows of no width.
    pub fn is_empty(&self) -> bool {
        self.rows == 0 || self.dim == 0
    }

    /// What every microkernel of this problem is handed, its operands bound at most `width` wide.
    ///
    /// # Assumptions
    ///
    /// - `width` is at least one and divides the dim.
    ///
    /// # Guarantees
    ///
    /// - The problem's element, dim and store, at `width`.
    pub fn work_item_at_width(&self, width: usize) -> SwigluWorkItem {
        SwigluWorkItem {
            element: self.element,
            dim: self.dim,
            store: self.store,
            lane_count: width,
        }
    }

    /// The widest width the operands bind at on `hw`: what their binding requires
    /// ([`binding_requirements`](Self::binding_requirements)), each read along the whole half, beside the
    /// other, settled at the device's widest read.
    ///
    /// # Guarantees
    ///
    /// - At least one, at most the device's widest read of the element, and dividing the dim.
    pub fn widest_width(&self, hw: &Hardware) -> usize {
        let mut vectorization = Vectorization::new();
        for requirement in SwigluOperand::along_run(self.dim).chain(self.binding_requirements()) {
            vectorization.require(requirement);
        }
        vectorization.width(SwigluOperand::Input, |_| hw.vector_ceiling(self.element))
    }

    /// What binding the operands requires of their width: each buffer's alignment (the up half
    /// lies a half into its row) and where its view starts.
    ///
    /// # Guarantees
    ///
    /// - Two alignments for each operand: its buffer's, and its view's start.
    pub fn binding_requirements(
        &self,
    ) -> impl Iterator<Item = VectorRequirement<SwigluOperand>> + '_ {
        SwigluOperand::ALL.into_iter().flat_map(move |operand| {
            let start = ElemAlignment::at_start(self.start_bytes.get(operand), self.element.size());
            [self.elem_alignments.get(operand), start]
                .map(|alignment| VectorRequirement::Aligned { operand, alignment })
        })
    }

    /// Every dimension of the problem at its extent, its rows and its width as the store states
    /// them: what a routine partitions.
    ///
    /// # Guarantees
    ///
    /// - Its rows' dimensions multiply to the problem's rows, and its width's to its dim.
    pub fn space(&self) -> Space {
        let dimensions = [
            self.store.rows_dimensions(self.rows),
            vec![(H, 2)],
            self.store.width_dimensions(self.dim),
        ]
        .concat();
        Space::new(&dimensions)
    }

    /// How one cube walks its box, `cube_box`, rows by a run of their width: each line of either
    /// half read once and of the output written once, in one stage held while it computes.
    ///
    /// # Guarantees
    ///
    /// - One stage, its reads and writes the global streams the cube moves, nothing shared.
    pub fn cube_staging(&self, cube_box: &Space) -> CubeStaging {
        let rows = cube_box.extent(R);
        let run = cube_box.cells() / rows / 2;
        let size = self.element.size();
        let stream = || GlobalStream {
            bytes: (rows * run * size) as u64,
            run_bytes: run * size,
        };
        CubeStaging {
            shared_reads: 0,
            shared_writes: 0,
            operations: (Self::OPERATIONS * rows * run) as f64,
            reads: vec![stream(), stream()],
            writes: vec![stream()],
            stages: 1,
            slot_count: 1,
            pipelining: cubecl::tile::stage::Pipelining::SINGLE,
            engine: cubecl::tile::launch::CopyEngine::Units,
            fill: cubecl::tile::launch::MoveFill::AsStored,
            drain_atomics: 0,
        }
    }

    /// A problem of fused rows of `2 · dim` dense elements of `element`, starting where their
    /// buffer does, and an output of dense rows: what a key describes, and what a routine's pure
    /// tests prepare against.
    pub fn dense(rows: usize, dim: usize, element: ElemType) -> Self {
        Self {
            rows,
            dim,
            element,
            elem_alignments: SwigluOperands {
                input: ElemAlignment::new(&[rows, 2, dim], &[2 * dim, dim, 1]),
                out: ElemAlignment::dense_rows(dim),
            },
            start_bytes: SwigluOperands { input: 0, out: 0 },
            store: RowStore::Plain,
        }
    }

    /// This problem, its output's rows stored as `store` says.
    pub fn stored(self, store: RowStore) -> Self {
        Self { store, ..self }
    }

    /// The operations an element costs ([`demand`](EstimatedProblem::demand) names them).
    const OPERATIONS: usize = 5;
}

impl EstimatedProblem for SwigluRoutineProblem {
    /// Each half read once and the output written once, at five operations an element: the
    /// negation, the exponential, the sum, the division and the product.
    fn demand(&self) -> Work {
        let elements = self.rows * self.dim;
        Work {
            compute_ops: Self::OPERATIONS * elements,
            bytes: 3 * elements * self.element.size(),
        }
    }
}
