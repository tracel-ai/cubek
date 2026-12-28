//! Composition planning pipeline: pure stage data types and crate-private planner passes.

mod fuser;
mod id_map;
mod id_set;
mod ir;
mod node;
pub mod planner;
mod rewriter;
mod stage;
mod stage_plan;
mod topological;
mod validator;

pub use ir::{
    AttentionBackwardMicrokernel, AttentionMicrokernel, ContractMicrokernel,
    CubeRegionContractKind, CubeRegionContractNode, CubeStagedContractNode, CubeWindowContractNode,
    DomainTransformMicrokernel, HypercubeShuffleContractNode, MapMicrokernel,
    MicrokernelComposition, MicrokernelNode, Nvfp4OutputLayoutKind, PlaneWindowContractNode,
    ReduceMicrokernel, RegionEpilogue,
};
pub use node::{ProblemCompositionParts, ProblemNode};
pub use stage::StageProblem;
pub use stage_plan::StagePlan;
