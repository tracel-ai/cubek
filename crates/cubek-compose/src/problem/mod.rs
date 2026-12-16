//! Pure mathematical problem composition IR over a single shared `Space`.

mod composition;
mod error;
mod id;
mod node;

pub use composition::ProblemComposition;
pub use error::DomainError;
pub use id::{DimensionRole, NodeId, ValueId, ValueSpec};
pub use node::ProblemNode;
