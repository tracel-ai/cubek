use crate::row_store::{RowStore, RunShare};
use cubecl::ir::ElemType;
use cubek_std::microkernel::{ArithmeticInstruction, UnitWork};

/// A row of this kind as its microkernels see it: the element every operand is stored in, the
/// dim the row spans, which every owner holds whole, how the row is stored, which decides the
/// runs an owner may split it into, and the widest width the operands bind at.
///
/// # Assumptions
///
/// - `lane_count` is at least one and divides `dim`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RmsNormWorkItem {
    pub element: ElemType,
    /// The normalized dim: what the mean divides by.
    pub dim: usize,
    /// How the rows are stored, which decides the runs an owner may write.
    pub store: RowStore,
    /// The widest width the operands bind at, which a microkernel plans its units' shares at: what
    /// the routine's binding of its operands settles before a microkernel is chosen.
    pub lane_count: usize,
}

impl RmsNormWorkItem {
    /// Lines of the row at [`lane_count`](Self::lane_count) elements a line.
    ///
    /// # Guarantees
    ///
    /// - Whole lines of the row, and at least one: a row of no elements is planned as one line.
    pub fn lines(&self) -> usize {
        RunShare::lines_of(self.dim, self.lane_count).max(1)
    }

    /// What one unit of `share` holds when it keeps its whole share of a run in registers beside
    /// its partial, its lines [`lane_count`](Self::lane_count) elements of the item's element wide.
    ///
    /// # Guarantees
    ///
    /// - A lower bound: what the unit keeps live, not what the compiler adds; the squares run on
    ///   the device's vector arithmetic.
    pub fn held_work(&self, share: RunShare) -> UnitWork {
        let bytes =
            share.per_unit_at_width(self.lane_count) * self.lane_count * self.element.size();
        UnitWork {
            instruction: ArithmeticInstruction::Vector,
            registers: bytes.div_ceil(size_of::<u32>()) as u32 + 1,
        }
    }
}
