use crate::attention::{AttentionOperand, AttentionWorkItem, CacheOrder};
use cubecl::tile::Space;
use cubek_std::layout::stored::OuterScale;
use cubek_std::microkernel::Microkernel;

/// A microkernel of this kind, as its routines and their blueprint read it beside what every
/// microkernel states.
pub trait AttentionMicrokernel:
    Microkernel<WorkItem = AttentionWorkItem, Operand = AttentionOperand, CubeSpace = Space>
    + core::fmt::Display
{
    /// The lines it reads each side of the cache in, which the launch binds them by.
    fn cache_order(&self) -> CacheOrder;

    /// `item` as its fragments read it: its operands at the element they reach the instruction
    /// in. As they are stored, unless its instruction reads them in another element.
    fn served(&self, item: &AttentionWorkItem) -> AttentionWorkItem {
        *item
    }

    /// Where the scale the values share whole is multiplied in, which the launch binds them for:
    /// into the output's sum for one that sums in its units' own registers. The keys' is the
    /// softmax's to apply, whatever holds the score.
    fn values_outer_scale(&self) -> OuterScale {
        OuterScale::Factored
    }
}
