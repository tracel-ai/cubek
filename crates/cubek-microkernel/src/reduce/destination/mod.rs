//! Stateful tile reduction [`Destination`](cubecl::tile::launch::Destination):
//! [`ReduceDestination`].

mod arg;
mod base;
mod opened;
mod operand;
mod served;

pub use arg::{ReduceDestinationArg, ReduceDestinationArgLaunch};
pub use base::ReduceDestination;
pub use opened::OpenedReduceDestination;
pub use operand::ReduceDestinationOperand;
pub use served::ServedReduceDestination;
