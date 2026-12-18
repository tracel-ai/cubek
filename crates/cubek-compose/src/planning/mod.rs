//! Composition planning pipeline: pure stage data types and crate-private planner passes.

mod fuser;
mod id_map;
mod id_set;
mod ir;
pub mod planner;
mod rewriter;
mod stage;
mod stage_plan;
mod topological;
mod validator;

pub use ir::{
    MapMicrokernel, MicrokernelComposition, MicrokernelNode, ReduceMicrokernel, RowNormMicrokernel,
};
pub use stage::StageProblem;
pub use stage_plan::StagePlan;
