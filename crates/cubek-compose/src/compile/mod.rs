//! Composition compilation pipeline: pure stage data types and crate-private compiler passes.

pub mod compiler;
mod dag;
mod fuser;
mod id_map;
mod id_set;
mod ir;
mod pattern;
mod rewriter;
mod stage;
mod stage_plan;
mod validator;

pub use ir::{
    AttentionBackwardMicrokernel, AttentionMicrokernel, ContractMicrokernel, MapMicrokernel,
    MicrokernelComposition, MicrokernelNode, ReduceMicrokernel, RowNormMicrokernel,
};
pub use pattern::Pattern;
pub use stage::StageProblem;
pub use stage_plan::StagePlan;
