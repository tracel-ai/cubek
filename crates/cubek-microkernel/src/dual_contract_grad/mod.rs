//! Recomputed-probability adjoint dual-contraction microkernels: [`row_grad`] (gradient of a
//! block of rows walking the visible steps) and [`col_grad`] (gradients of a block of steps and
//! values walking the visible rows). Shared operands, work item, and plane fragment helpers live
//! in `base`; axes and step visibility live in [`dual_contract`](crate::dual_contract).

mod base;
pub mod col_grad;
pub mod row_grad;

pub use base::{
    DUAL_CONTRACT_GRAD_NO_DIMS, DualContractGradOperand, DualContractGradOperands,
    DualContractGradWorkItem,
};
