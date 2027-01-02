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
    ContractMicrokernel, CubeDualContractGradKind, CubeDualContractGradNode, CubeDualContractKind,
    CubeDualContractNode, CubeRegionContractKind, CubeRegionContractNode, CubeStagedContractNode,
    CubeUnitsContractNode, CubeWindowContractNode, DomainTransformMicrokernel,
    HypercubeDualContractGradNode, HypercubeDualContractKind, HypercubeDualContractNode,
    HypercubeShuffleContractNode, MapMicrokernel, MicrokernelComposition, MicrokernelNode,
    Nvfp4OutputLayoutKind, PlaneDualContractGradKind, PlaneDualContractGradNode,
    PlaneWindowContractNode, ReduceMicrokernel, RegionEpilogue, UnitDualContractGradKind,
    UnitDualContractGradNode, UnitDualContractNode,
};
pub use node::{ContractProblemRef, ProblemCompositionParts, ProblemNode, ReduceProblemRef};
pub use stage::StageProblem;
pub use stage_plan::StagePlan;
