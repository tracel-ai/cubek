//! Compositional microkernel engine for CubeK.
//!
//! Operations describe their mathematical specification declaratively as a [`ProblemComposition`]
//! DAG over one shared [`Space`](cubecl::tile::Space) built from elementary nodes (`Contract`,
//! `Map`, `Reduce`, `Scan`, `Scatter`, and optional domain `Extension`s). Exact algebraic
//! rewrites normalize the graph, the planner enumerates valid [`FusionCut`]s and scope-level
//! [`RoutineSettings`] (`UnitRoutine`, `PlaneRoutine`, `CubeRoutine`, `HypercubeRoutine`), and
//! compile-time expansion (`expand`) unrolls every [`MicrokernelComposition`] onto single-task
//! microkernels through [`MicrokernelSet`] with zero GPU runtime dispatch.

pub mod execute;
pub mod expand;
pub mod plan;
pub mod problem;
pub mod reference;
pub mod relayout;
pub mod rewrite;
pub mod routines;

pub use execute::{ComposedCandidate, ComposedOp, ComposedSink, GraphInputs};
pub use expand::{MicrokernelSet, StandardMicrokernelSet, TileTable};
pub use plan::{
    Blueprint, CompositionKey, ContractMicrokernelKind, CubeSettings, FusionCut, HypercubeMerge,
    HypercubeSchedule, HypercubeSettings, MicrokernelCall, MicrokernelCatalog,
    MicrokernelComposition, NodeMicrokernelSetting, PlanSettings, PlaneSettings, PreparedLaunch,
    PreparedPlan, RoutineSettings, StagingPlan, Strategy, TileBinding, UnitSettings, legal_cuts,
    plan_candidates, prepare_configured, prepare_stage_with,
};
pub use problem::{
    DimensionRole, DomainError, NodeId, ProblemComposition, ProblemNode, ValueId, ValueSpec,
};
pub use reference::{CompositionReference, HostTensor};
pub use relayout::Relayout;
pub use rewrite::{RewrittenComposition, rewrite};
pub use routines::{
    CubeRoutine, HypercubeRoutine, PlaneRoutine, UnitRoutine, cube_kernel, hypercube_kernel,
    plane_kernel, unit_kernel,
};
