//! Operand identifiers, pure problem-level metadata, kernel-selection binding metadata, and
//! validated stored operands: [`TensorId`], [`NodeId`], [`ProjectionKind`], [`ResampleMode`],
//! [`NearestResampleMode`], [`ResampleRational`], [`ResampleAxis`], [`WindowDirection`],
//! [`PrngDistribution`], [`FftLayout`], [`FftStageKind`], [`InlineDims`], [`StoredTileSpec`],
//! [`CodebookSpec`], [`OperandSpec`], [`OperandBindingSpec`], and [`StoredOperand`].

mod binding;
mod distribution;
mod domain;
mod node_id;
mod projection;
mod spec;
mod stored;
mod tensor_id;

pub use binding::{
    CodebookSpec, InlineDims, MAX_INLINE_DIM_COUNT, OperandBindingSpec, StoredTileSpec,
};
pub use distribution::PrngDistribution;
pub use domain::{FftLayout, FftStageKind};
pub use node_id::NodeId;
pub use projection::{
    NearestResampleMode, ProjectionKind, ResampleAxis, ResampleMode, ResampleRational,
    WindowDirection,
};
pub use spec::OperandSpec;
pub use stored::StoredOperand;
pub use tensor_id::TensorId;
