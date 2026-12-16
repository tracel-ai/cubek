//! Structural planning, per-routine launch blueprints, settings, fusion cuts, and autotune keys.

mod blueprint;
mod composition;
mod cuts;
mod formats;
mod key;
mod planner;
mod prepared;
mod settings;
mod strategy;

pub use blueprint::{
    CubeBlueprint, KernelPlan, LaunchBlueprint, PlaneBlueprint, TileBinding, UnitBlueprint,
};
pub use composition::{
    ContractMicrokernelKind, MicrokernelCall, MicrokernelComposition, StandardCall,
};
pub use cuts::{CutEnumerator, FusionCut};
pub use formats::{DEFAULT_ACCUM_ELEM, ProblemFormats};
pub use key::CompositionKey;
pub use planner::Planner;
pub use prepared::{PreparedLaunch, PreparedPlan};
pub use settings::{
    ContractChoice, CubeSettings, CutChoice, PlanSettings, PlaneSettings, RoutineSettings,
    UnitSettings,
};
pub use strategy::Strategy;
