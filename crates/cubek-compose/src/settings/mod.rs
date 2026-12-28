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
    B, CacheLines, CacheOrder, CubeColGradMicrokernelSettings, CubeDualContractGradSettings,
    CubeDualContractSettings, CubeRowGradMicrokernelSettings,
    CubeStagedDualContractMicrokernelSettings, CubeUnstagedDualContractMicrokernelSettings, D, DV,
    DualContractCacheKind, DualContractGradOperand, DualContractGradOperands, DualContractOperand,
    DualContractOperands, DualContractReading, DualContractRowOrder, DualContractWorkItem, G,
    HypercubeColGradMicrokernelSettings, HypercubeDualContractGradSettings,
    HypercubeDualContractSettings, HypercubeStagedDualContractMicrokernelSettings,
    HypercubeUnstagedDualContractMicrokernelSettings, KV, PlaneColGradMicrokernelSettings,
    PlaneCopyCastMicrokernelSettings, PlaneDualContractGradSettings,
    PlaneRowDotMicrokernelSettings, PlaneRowGradMicrokernelSettings,
    PlaneShuffleDualContractMicrokernelSettings, Q, S, ScoreHolder, UnitColGradMicrokernelSettings,
    UnitDualContractGradSettings, UnitDualContractMicrokernelSettings, UnitDualContractSettings,
    UnitRowGradMicrokernelSettings,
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
