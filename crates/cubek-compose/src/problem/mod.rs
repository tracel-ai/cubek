//! Declarative mathematical problem compositions (`ProblemComposition`), their incremental builder
//! (`CompositionBuilder`), value specifications (`ValueSpec`), elementary nodes (`ProblemNode`),
//! and domain validation errors (`DomainError`).

mod builder;
mod composition;
mod error;
mod id;
mod node;

pub use builder::CompositionBuilder;
pub use composition::ProblemComposition;
pub use error::DomainError;
pub use id::{DimensionRole, NodeId, ValueId, ValueSpec};
pub use node::ProblemNode;
