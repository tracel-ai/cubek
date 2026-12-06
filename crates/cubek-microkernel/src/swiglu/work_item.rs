use crate::row_store::RowStore;
use crate::swiglu::SwigluOperand;
use cubecl::ir::ElemType;
use cubecl::tile::launch::{VectorRequirement, Vectorization};
use cubek_std::Hardware;

/// A row of this kind as its microkernels see it: the element every operand is stored in, the
/// width of each half of the fused row, which the output takes, and how the output is stored,
/// which decides the runs a cube may encode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SwigluWorkItem {
    pub element: ElemType,
    /// The width of the gate, of the up and of the output: half the fused row.
    pub dim: usize,
    /// Elements of a run of a pair the fused row lies in: `dim` for `[gate | up]` rows. A line
    /// of the input lies inside one run.
    pub run: usize,
    /// How the output is stored, which decides the runs a cube may encode.
    pub store: RowStore,
}

impl SwigluWorkItem {
    /// The width every operand binds at on `hw`: what the operands' one requirement, read along
    /// the whole row ([`SwigluOperand::require_along_run`]), settles at the device's widest read.
    /// The halves are bound as runs of `dim` starting on a whole read, so nothing else narrows it;
    /// a microkernel sizes its run at it, and a routine declines a blueprint that binds another.
    pub fn width(&self, hw: &Hardware) -> usize {
        let mut vectorization = Vectorization::new();
        SwigluOperand::require_along_run(self.dim, &mut vectorization);
        vectorization.require(VectorRequirement::Access {
            operand: SwigluOperand::Input,
            elements: self.input_line_elements(),
        });
        vectorization.width(SwigluOperand::Input, |_| hw.vector_ceiling(self.element))
    }

    /// The elements a line of the input may hold: a whole half where the row is one pair, and
    /// otherwise the stretch of a half the input lays before the other half's
    /// ([`interleaved_lines`](Self::interleaved_lines)), so a line lies inside it: a packed
    /// store's block, or one element of a plain or scaled store, whose row is read in the pieces
    /// it is stored in, the half after the row's width, and so is read a value a line.
    pub fn input_line_elements(&self) -> usize {
        match (self.run < self.dim, self.store) {
            (false, _) => self.run,
            (true, RowStore::Packed { block, .. }) => block,
            (true, RowStore::Plain | RowStore::Scaled) => 1,
        }
    }

    /// Lines of one half the fused input lays before the next lines of the other half, read in
    /// lines of `width`: `None` where the row is one pair, each half whole. A row in pairs of
    /// runs is read in the pieces it is stored in, the pair and the run's position as pieces of
    /// the row's width, so its halves interleave at its innermost piece: a packed store's block,
    /// or a plain or scaled store's element.
    pub fn interleaved_lines(&self, width: usize) -> Option<usize> {
        (self.run < self.dim).then(|| self.input_line_elements().div_ceil(width).max(1))
    }

    /// Lines of the row at [`width`](Self::width).
    pub fn lines(&self, hw: &Hardware) -> usize {
        self.dim.div_ceil(self.width(hw)).max(1)
    }
}
