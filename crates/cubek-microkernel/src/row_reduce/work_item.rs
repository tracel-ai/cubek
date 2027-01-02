use crate::row_reduce::RowReduceProgram;
use crate::row_store::{RowStore, RunShare};
use cubecl::ir::ElemType;
use cubek_std::Hardware;
use cubek_std::microkernel::{ArithmeticInstruction, UnitWork};

/// Row-wise single- or two-pass row-reduction work item described to row-reduce microkernels: the
/// compile-time program, input and output storage elements, reduced row extent, output storage
/// layout, and widest vector lane count admitted by operand bindings.
///
/// # Assumptions
///
/// - `lane_count` is at least one and divides `dim_count`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RowReduceWorkItem {
    /// Compile-time single- or two-pass row-reduction program executed on each row.
    pub program: RowReduceProgram,
    /// Floating-point element type shared by the input and optional auxiliary tiles.
    pub element: ElemType,
    /// Floating-point element type written to the output (or staging buffer under encoded stores).
    pub out_element: ElemType,
    /// Number of elements along the reduced row dimension.
    pub dim_count: usize,
    /// Output row storage layout governing cube run granularity.
    pub store: RowStore,
    /// Widest vector lane count admitted by the operands' bindings.
    pub lane_count: usize,
}

impl RowReduceWorkItem {
    /// Whole lines of the row at [`lane_count`](Self::lane_count) elements per line.
    ///
    /// # Guarantees
    ///
    /// - Whole lines of the row, and at least one: an empty row is planned as one line.
    ///
    /// # Panics
    ///
    /// Panics if `self.lane_count == 0`, violating [`RowReduceWorkItem`]'s Assumption.
    pub fn lines(&self) -> usize {
        RunShare::lines_of(self.dim_count, self.lane_count).max(1)
    }

    /// Lower-bound register footprint of one unit holding its share of `share` in registers beside
    /// its reduction partial(s) (and optional `amax` accumulator when `program.has_amax_output`).
    ///
    /// # Guarantees
    ///
    /// - Counts the live held-row lines at [`RowReduceProgram::held_element`], one `f32` partial
    ///   register, one extra `f32` register when `program.has_second_pass()` is true, and one
    ///   extra `f32` register when `program.has_amax_output` is true, running on vector arithmetic.
    ///
    /// # Panics
    ///
    /// Panics if `self.lane_count == 0` or `share.units == 0`, violating [`RowReduceWorkItem`]'s
    /// or [`RunShare`]'s Assumption.
    pub fn held_work(&self, share: RunShare) -> UnitWork {
        let held_elem = self.program.held_element(self.element);
        let bytes = share.per_unit_at_width(self.lane_count) * self.lane_count * held_elem.size();
        UnitWork {
            instruction: ArithmeticInstruction::Vector,
            registers: bytes.div_ceil(size_of::<u32>()) as u32
                + 1
                + u32::from(self.program.has_second_pass())
                + u32::from(self.program.has_amax_output),
        }
    }

    /// Returns `true` when `self.program` requires no `amax` output, or `self.store` is
    /// [`RowStore::Plain`] and `hw` supports global `u32` atomic load-store and max.
    pub fn supports_amax_on(&self, hw: &Hardware) -> bool {
        !self.program.has_amax_output
            || (self.store == RowStore::Plain && self.program.supports_amax_on(hw))
    }
}
