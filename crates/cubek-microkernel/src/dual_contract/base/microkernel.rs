use crate::dual_contract::{CacheOrder, DualContractOperand, DualContractWorkItem};
use cubecl::tile::Space;
use cubek_std::microkernel::Microkernel;

/// A microkernel of this kind, as its routines and their blueprint read it beside what every
/// microkernel states.
pub trait DualContractMicrokernel:
    Microkernel<WorkItem = DualContractWorkItem, Operand = DualContractOperand, CubeSpace = Space>
    + core::fmt::Display
{
    /// The lines it reads each side of the cache in, which the launch binds them by.
    fn cache_order(&self) -> CacheOrder;

    /// `item` as its fragments read it: its operands at the element they reach the instruction
    /// in. As they are stored, unless its instruction reads them in another element.
    fn served(&self, item: &DualContractWorkItem) -> DualContractWorkItem {
        *item
    }

    /// Words one unit reads side by side of a row of `operand`, a side of a packed cache whose
    /// codes it looks up in lines of `width` elements. One, unless its units hold runs of lines.
    fn words_per_run(
        &self,
        _item: &DualContractWorkItem,
        _operand: DualContractOperand,
        _width: usize,
    ) -> usize {
        1
    }
}
