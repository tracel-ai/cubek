//! Stateful block-quantized row-encoding [`Destination`](cubecl::tile::launch::Destination):
//! [`EncodedRowDestination`] and [`EncodedRowDestinationOperand`].

mod arg;
mod base;
mod opened;
mod operand;
mod served;

pub use arg::{EncodedRowDestinationArg, EncodedRowDestinationArgLaunch};
pub use base::EncodedRowDestination;
pub use opened::OpenedEncodedRowDestination;
pub use operand::EncodedRowDestinationOperand;
pub use served::ServedEncodedRowDestination;
