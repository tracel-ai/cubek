//! Scope-prefixed tunable settings: [`UnitCompositionSettings`], [`UnitContractSettings`],
//! [`PlaneCompositionSettings`], [`PlaneContractSettings`], [`PlaneShuffleContractSettings`],
//! [`PlaneTileCastSettings`], [`OnlineSoftmaxMergeSettings`], [`RowDotSettings`],
//! [`PlaneCopyCastSettings`], [`CubeCompositionSettings`], [`CubeContractSettings`],
//! [`CubeFillEngineKind`], [`CubeTiledStoreKind`], [`CubeShuffleStoreKind`],
//! [`CubeTiledContractSettings`], [`CubeRowReduceMode`], [`CubeTopKMethod`],
//! [`HypercubeCompositionSettings`], [`HypercubeReduceMode`], [`HypercubeTiledContractSettings`],
//! [`DualContractRowOrder`], [`UnitDualContractSettings`], [`CubeDualContractSettings`],
//! [`HypercubeDualContractSettings`], [`UnitDualContractGradSettings`],
//! [`PlaneDualContractGradSettings`], [`CubeDualContractGradSettings`],
//! [`HypercubeDualContractGradSettings`], and [`ScopeSettings`].

mod cube;
mod dual_contract;
mod hypercube;
mod plane;
mod scope;
mod unit;

pub use cube::{
    CubeCompositionSettings, CubeContractSettings, CubeFillEngineKind, CubeRowReduceMode,
    CubeShuffleStoreKind, CubeTiledContractSettings, CubeTiledStoreKind, CubeTopKMethod,
};
pub use dual_contract::{
    B, CacheLines, CacheOrder, CubeDualContractGradSettings, CubeDualContractSettings,
    CubeStagedDualContractMicrokernelSettings, CubeUnstagedDualContractMicrokernelSettings, D, DV,
    DualContractCacheKind, DualContractOperand, DualContractOperands, DualContractReading,
    DualContractRowOrder, DualContractWorkItem, G, HypercubeDualContractGradSettings,
    HypercubeDualContractSettings, HypercubeStagedDualContractMicrokernelSettings,
    HypercubeUnstagedDualContractMicrokernelSettings, KV, PlaneDualContractGradSettings,
    PlaneShuffleDualContractMicrokernelSettings, Q, S, UnitDualContractGradSettings,
    UnitDualContractMicrokernelSettings, UnitDualContractSettings,
};
pub use hypercube::{
    HypercubeCompositionSettings, HypercubeReduceMode, HypercubeTiledContractSettings,
};
pub use plane::{
    OnlineSoftmaxMergeSettings, PlaneCompositionSettings, PlaneContractSettings,
    PlaneCopyCastSettings, PlaneShuffleContractSettings, PlaneStageSettings, PlaneTileCastSettings,
    RowDotSettings,
};
pub use scope::ScopeSettings;
pub use unit::{UnitCompositionSettings, UnitContractSettings};
