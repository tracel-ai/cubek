use crate::row_store::{RowStore, RunShare};
use cubecl::ir::ElemType;

/// A row of this kind as its microkernels see it: the element every operand is stored in, the
/// width of each half of the fused row, which the output takes, how the output is stored, which
/// decides the runs a cube may encode, and the widest width the operands bind at.
///
/// # Assumptions
///
/// - `lane_count` is at least one and divides `dim`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SwigluWorkItem {
    pub element: ElemType,
    /// The width of the gate, of the up and of the output: half the fused row.
    pub dim: usize,
    /// How the output is stored, which decides the runs a cube may encode.
    pub store: RowStore,
    /// The widest width the operands bind at, which a microkernel counts its runs in: what the
    /// routine's binding of its operands settles before a microkernel is chosen.
    pub lane_count: usize,
}

impl SwigluWorkItem {
    /// Lines of the row at [`lane_count`](Self::lane_count) elements a line.
    ///
    /// # Guarantees
    ///
    /// - Whole lines of the row, and at least one: a row of no elements is planned as one line.
    pub fn lines(&self) -> usize {
        RunShare::lines_of(self.dim, self.lane_count).max(1)
    }
}
