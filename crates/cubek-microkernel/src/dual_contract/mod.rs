//! Bridged dual-contraction microkernels (`softmax(lhs · rhs0ᵀ · scale) · rhs1`), a folder per
//! scope ([`unit`](mod@unit), [`plane`], [`cube`], [`hypercube`]). Beside them lies the problem
//! model shared across scopes: [`DualContractWorkItem`], its axes and operands, [`VisibleSteps`],
//! and [`DualContractMicrokernel`]. Where workers split a row's steps, partials are merged by
//! [`online_softmax_merge`](crate::online_softmax_merge).

mod base;
pub mod cube;
pub mod hypercube;
pub mod plane;
pub mod unit;
mod walkers;

#[cfg(feature = "testing")]
pub use base::DualContractRead;
#[cfg(not(feature = "testing"))]
pub(crate) use base::DualContractRead;
pub use base::{
    B, CacheLines, CacheOrder, D, DV, DualContractCacheKind, DualContractMicrokernel,
    DualContractOperand, DualContractOperands, DualContractReading, DualContractStagingCount,
    DualContractWorkItem, G, InterleavedStepTurn, KV, PackedCodes, Q, S, StepBias, StepRange,
    StepSpan, StepSplit, VisibleSteps,
};
