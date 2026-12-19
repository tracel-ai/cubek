use crate::map::MapProgram;
use crate::row_store::{RowStore, RunShare};
use cubecl::ir::ElemType;

/// Row-wise pointwise work item described to map microkernels: the bytecode program, the floating-
/// point storage element, the innermost row extent, the output storage format, and the widest
/// vector lane count admitted by operand bindings.
///
/// # Assumptions
///
/// - `lane_count` is at least one and divides `dim_count`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MapWorkItem {
    /// Pointwise bytecode program executed over each run.
    pub program: MapProgram,
    /// Floating-point element type shared by inputs and staged output.
    pub element: ElemType,
    /// Number of elements along the innermost row dimension.
    pub dim_count: usize,
    /// Output row storage layout governing cube run granularity.
    pub store: RowStore,
    /// Widest vector lane count admitted by the operands' bindings.
    pub lane_count: usize,
}

impl MapWorkItem {
    /// Whole lines of the row at [`lane_count`](Self::lane_count) elements per line.
    ///
    /// # Guarantees
    ///
    /// - Whole lines of the row, and at least one: an empty row is planned as one line.
    ///
    /// # Panics
    ///
    /// Panics if `self.lane_count == 0`, violating [`MapWorkItem`]'s Assumption.
    pub fn lines(&self) -> usize {
        RunShare::lines_of(self.dim_count, self.lane_count).max(1)
    }
}
