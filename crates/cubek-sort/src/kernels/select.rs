//! Which sort routine sorts a tensor, and at what settings.

use crate::kernels::{SortKernel, SortStrategy, UnitSortRoutine};
use cubek_std::Hardware;
use cubek_std::routine::Routine;

/// The kernel `strategy` runs on `hw`: the unit routine, the only one there is yet.
pub fn select(strategy: SortStrategy, hw: &Hardware) -> SortKernel {
    match strategy {
        SortStrategy::Specific(kernel) => kernel,
        SortStrategy::Selected => SortKernel::Unit(UnitSortRoutine::settings(hw)[0]),
    }
}
