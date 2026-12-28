//! Scope-prefixed tunable settings: [`UnitCompositionSettings`], [`UnitContractSettings`],
//! [`PlaneCompositionSettings`], [`PlaneContractSettings`], [`PlaneShuffleContractSettings`],
//! [`PlaneTileCastSettings`], [`CubeCompositionSettings`], [`CubeContractSettings`],
//! [`CubeFillEngineKind`], [`CubeTiledStoreKind`], [`CubeShuffleStoreKind`],
//! [`CubeTiledContractSettings`], [`CubeRowReduceMode`], [`CubeTopKMethod`],
//! [`HypercubeCompositionSettings`], [`HypercubeReduceMode`], [`HypercubeTiledContractSettings`],
//! and [`ScopeSettings`].

mod cube;
mod hypercube;
mod plane;
mod scope;
mod unit;

pub use cube::{
    CubeCompositionSettings, CubeContractSettings, CubeFillEngineKind, CubeRowReduceMode,
    CubeShuffleStoreKind, CubeTiledContractSettings, CubeTiledStoreKind, CubeTopKMethod,
};
pub use hypercube::{
    HypercubeCompositionSettings, HypercubeReduceMode, HypercubeTiledContractSettings,
};
pub use plane::{
    PlaneCompositionSettings, PlaneContractSettings, PlaneShuffleContractSettings,
    PlaneTileCastSettings,
};
pub use scope::ScopeSettings;
pub use unit::{UnitCompositionSettings, UnitContractSettings};
