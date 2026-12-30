//! Pure structural extraction, ring staging, analytical walk estimation, and launch preparation
//! for recomputed-probability adjoint dual-contraction stages (`RowGrad`, `ColGrad`, `JointGrad`).

mod estimate;
mod preparer;
mod specs;
mod stages;

pub use preparer::DualContractGradPreparer;
pub use specs::{
    DUAL_CONTRACT_GRAD_NO_ATOMIC_ADD, DUAL_CONTRACT_GRAD_ONE_HEAD_GROUP, DualContractGradSpecs,
};
