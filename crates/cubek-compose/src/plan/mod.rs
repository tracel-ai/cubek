//! Compositional planning: `CompositionKey`, `FusionCut`, `MicrokernelComposition`, `Blueprint`,
//! per-Routine `Settings`, `Strategy`, `PreparedPlan`, and `MicrokernelCatalog` / `Planner`.

mod blueprint;
mod composition;
mod cuts;
mod key;
mod planner;
mod prepared;
mod settings;
mod strategy;

pub use blueprint::{Blueprint, StagingPlan, TileBinding};
pub use composition::{ContractMicrokernelKind, MicrokernelCall, MicrokernelComposition};
pub use cuts::{FusionCut, legal_cuts};
pub use key::CompositionKey;
pub use planner::{
    CatalogEntry, DEFAULT_MAX_CANDIDATES, MicrokernelCatalog, plan_candidates, prepare_configured,
    prepare_stage_with,
};
pub use prepared::{PreparedLaunch, PreparedPlan};
pub use settings::{
    CubeSettings, HypercubeMerge, HypercubeSchedule, HypercubeSettings, NodeMicrokernelSetting,
    PlanSettings, PlaneSettings, RoutineSettings, UnitSettings,
};
pub use strategy::Strategy;
