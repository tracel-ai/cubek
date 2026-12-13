use crate::row_store::RowStore;
use cubecl::ir::ElemType;

/// A row of this kind as its microkernels see it: the element every operand is stored in, the
/// width of each half of the fused row, which the output takes, how the output is stored, which
/// decides the runs a cube may encode, and the widest width the operands bind at.
///
/// # Assumptions
///
/// - `width` divides `dim`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SwigluWorkItem {
    pub element: ElemType,
    /// The width of the gate, of the up and of the output: half the fused row.
    pub dim: usize,
    /// How the output is stored, which decides the runs a cube may encode.
    pub store: RowStore,
    /// The widest width the operands bind at, which a microkernel counts its runs in: what the
    /// routine's binding of its operands settles before a microkernel is chosen.
    pub width: usize,
}

impl SwigluWorkItem {
    /// Lines of the row at [`width`](Self::width).
    pub fn lines(&self) -> usize {
        self.dim.div_ceil(self.width.max(1)).max(1)
    }
}
