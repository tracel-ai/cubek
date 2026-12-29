//! Scope-prefixed tunable settings: [`UnitCompositionSettings`], [`UnitContractSettings`],
//! [`PlaneCompositionSettings`], [`PlaneContractSettings`], [`PlaneShuffleContractSettings`],
//! [`PlaneTileCastSettings`], [`OnlineSoftmaxMergeSettings`], [`RowDotSettings`],
//! [`PlaneCopyCastSettings`], [`CubeCompositionSettings`], [`CubeWindowedContractSettings`],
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
    CubeUnitsContractSettings, CubeWindowedContractSettings,
};
pub use cubek_microkernel::dual_contract::cube::{
    CubeStagedDualContractMicrokernelSettings, CubeUnstagedDualContractMicrokernelSettings,
};
pub use cubek_microkernel::dual_contract::hypercube::{
    HypercubeStagedDualContractMicrokernelSettings,
    HypercubeUnstagedDualContractMicrokernelSettings,
};
pub use cubek_microkernel::dual_contract::plane::{
    PlaneShuffleDualContractMicrokernelSettings, ScoreHolder,
};
pub use cubek_microkernel::dual_contract::unit::UnitDualContractMicrokernelSettings;
pub use cubek_microkernel::dual_contract::{
    B, CacheLines, CacheOrder, D, DV, DualContractCacheKind, DualContractOperand,
    DualContractOperands, DualContractReading, DualContractWorkItem, G, KV, Q, S,
};
pub use cubek_microkernel::dual_contract_grad::col_grad::cube::CubeColGradMicrokernelSettings;
pub use cubek_microkernel::dual_contract_grad::col_grad::hypercube::HypercubeColGradMicrokernelSettings;
pub use cubek_microkernel::dual_contract_grad::col_grad::plane::PlaneColGradMicrokernelSettings;
pub use cubek_microkernel::dual_contract_grad::col_grad::unit::UnitColGradMicrokernelSettings;
pub use cubek_microkernel::dual_contract_grad::row_grad::cube::CubeRowGradMicrokernelSettings;
pub use cubek_microkernel::dual_contract_grad::row_grad::plane::PlaneRowGradMicrokernelSettings;
pub use cubek_microkernel::dual_contract_grad::row_grad::unit::UnitRowGradMicrokernelSettings;
pub use cubek_microkernel::dual_contract_grad::{
    DualContractGradOperand, DualContractGradOperands,
};
pub use cubek_microkernel::map::plane::PlaneCopyCastMicrokernelSettings;
pub use cubek_microkernel::row_reduce::plane::dot::PlaneRowDotMicrokernelSettings;
pub use dual_contract::{
    CubeDualContractGradSettings, CubeDualContractSettings, DualContractRowOrder,
    HypercubeDualContractGradSettings, HypercubeDualContractSettings,
    PlaneDualContractGradSettings, UnitDualContractGradSettings, UnitDualContractSettings,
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
