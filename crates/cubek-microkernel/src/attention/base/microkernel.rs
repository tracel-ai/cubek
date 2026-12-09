use crate::attention::{AttentionCubeSpace, AttentionOperand, AttentionWorkItem, CacheOrder};
use cubek_std::microkernel::Microkernel;

/// A microkernel of this kind, as its routines and their blueprint read it beside what every
/// microkernel states.
pub trait AttentionMicrokernel:
    Microkernel<
        WorkItem = AttentionWorkItem,
        Operand = AttentionOperand,
        CubeSpace = AttentionCubeSpace,
    > + core::fmt::Display
{
    /// The lines it reads each side of the cache in, which the launch binds them by.
    fn cache_order(&self) -> CacheOrder;

    /// `item` as its fragments read it: its operands at the element they reach the instruction
    /// in. As they are stored, unless its instruction reads them in another element.
    fn served(&self, item: &AttentionWorkItem) -> AttentionWorkItem {
        *item
    }
}
