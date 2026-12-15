mod base;
mod dimensions;
mod extents;
mod flatten;
mod gather;
mod groups;
mod phases;
mod views;

pub use base::ConvRoles;
pub use flatten::ConvFlatten;
pub use gather::ConvGather;
pub use groups::{ChannelAxis, ConvChannelOperands, ConvGrouping, LoneChannelKind};
pub use phases::ConvPhasing;
pub use views::ViewOrder;
