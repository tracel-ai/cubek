//! Operand identifiers, pure problem-level metadata, kernel-selection binding metadata, and
//! validated stored operands: [`TensorId`], [`NodeId`], [`ProjectionKind`], [`ResampleMode`],
//! [`NearestResampleMode`], [`CodebookSpec`], [`OperandSpec`], [`OperandBindingSpec`], and
//! [`StoredOperand`].

mod binding;
mod node_id;
mod projection;
mod spec;
mod stored;
mod tensor_id;

pub use binding::{CodebookSpec, OperandBindingSpec};
pub use node_id::NodeId;
pub use projection::{NearestResampleMode, ProjectionKind, ResampleMode};
pub use spec::OperandSpec;
pub use stored::StoredOperand;
pub use tensor_id::TensorId;
