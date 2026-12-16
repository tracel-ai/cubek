//! Compositional microkernel engine for CubeK.
//!
//! Public facades:
//! - [`CompositionBuilder`]: incremental builder producing validated [`ProblemComposition`] DAGs
//!   over one shared [`Space`](cubecl::tile::Space).
//! - [`ComposedOp`]: normalizes a [`ProblemComposition`] with exact algebraic rewrites, plans
//!   ranked [`ComposedCandidate`]s, and launches them on a device.
//! - [`ComposedCandidate`]: prepared, launchable single- or multi-stage plan ready for direct
//!   execution or autotune racing.
//! - [`Relayout`]: tensor copy, transpose, untile, and cast expressed as `Map(identity)`.
//! - [`MicrokernelSet`] and [`StandardMicrokernelSet`]: compile-time microkernel dispatchers
//!   operating on [`TileTable`].
//! - [`CompositionReference`]: host `f64` reference evaluator for verifying composed kernels.

mod execute;
mod expand;
mod plan;
mod problem;
mod reference;
mod relayout;
mod rewrite;
mod routines;

pub use execute::{ComposedCandidate, ComposedOp, ComposedSink, GraphInputs};
pub use expand::{MicrokernelSet, StandardMicrokernelSet, TileTable};
pub use plan::{
    CompositionKey, ContractChoice, ContractMicrokernelKind, CubeBlueprint, CubeSettings,
    CutChoice, DEFAULT_ACCUM_ELEM, FusionCut, KernelPlan, LaunchBlueprint, MicrokernelCall,
    MicrokernelComposition, PlanSettings, PlaneBlueprint, PlaneSettings, PreparedLaunch,
    PreparedPlan, ProblemFormats, RoutineSettings, StandardCall, Strategy, TileBinding,
    UnitBlueprint, UnitSettings,
};
pub use problem::{
    CompositionBuilder, DimensionRole, DomainError, NodeId, ProblemComposition, ProblemNode,
    ValueId, ValueSpec,
};
pub use reference::{CompositionReference, HostTensor};
pub use relayout::{RELAYOUT_SHAPE_MISMATCH, Relayout};
