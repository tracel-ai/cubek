//! The microkernels every kernel family is built from. What a microkernel and its scope are, and
//! the [`Microkernel`](cubek_std::microkernel::Microkernel) trait and estimate every one shares,
//! are cubek-std's ([`microkernel`](cubek_std::microkernel)). Beyond a smaller scope's, a
//! microkernel here may be built from microkernels of another problem: a dual contraction scores
//! its steps with a matmul microkernel.
//!
//! Nothing here is launched. A kernel places microkernels over a grid, binds its tensors and
//! launches; the kernels live in their own crates.
//!
//! Each family's public facades, behind its feature:
//!
//! - `arrival`: `HypercubeArrivalGate`.
//! - `codebook`: `CodebookStepReader`, `TileStepReader`, and `PackedCodebookStepReader`.
//! - `matmul`: `UnitRegistersMatmulMicrokernel`, `PlaneFragmentMatmulMicrokernel`,
//!   `PlaneShuffleMatmulMicrokernel`, `PlaneWindowMatmulMicrokernel`,
//!   `CubeStagedMatmulMicrokernel`, `CubeStagedIntegerMatmulMicrokernel`,
//!   `CubeShuffleMatmulMicrokernel`, `HypercubeStagedMatmulMicrokernel`,
//!   `CubeStagedMatmulResolved`, `CubeStagedIntegerMatmulResolved`, `CubeShuffleMatmulResolved`,
//!   `HypercubeStagedMatmulResolved`, `BiasEpilogue`, and `MatmulMicrokernel`.
//! - `dual_contract`: `UnitDualContractMicrokernel`, `PlaneFragmentDualContractMicrokernel`,
//!   `PlaneShuffleDualContractMicrokernel`, `CubeStagedDualContractMicrokernel`,
//!   `CubeStagedRegistersDualContractMicrokernel`, `CubeUnstagedDualContractMicrokernel`, `HypercubeStagedDualContractMicrokernel`,
//!   `HypercubeUnstagedDualContractMicrokernel`, `VisibleSteps`, `StepBias`, and
//!   `DualContractMicrokernel`.
//! - `online_softmax_merge`: `PlaneOnlineSoftmaxMergeMicrokernel` and
//!   `HypercubeOnlineSoftmaxMergeMicrokernel`.
//! - `dual_contract_grad`: `UnitColGradMicrokernel`, `PlaneColGradMicrokernel`,
//!   `CubeColGradMicrokernel`, `HypercubeColGradMicrokernel`, `UnitRowGradMicrokernel`,
//!   `PlaneRowGradMicrokernel`, and `CubeRowGradMicrokernel`.
//! - `reduce`: `UnitDirectReduceMicrokernel`, `PlaneShuffleReduceMicrokernel`,
//!   `PlaneLineReduceMicrokernel`, `PlaneColumnsReduceMicrokernel`,
//!   `CubeStagedReduceMicrokernel`, `CubeLineReduceMicrokernel`, `CubeColumnsReduceMicrokernel`,
//!   `CubeStridedReduceMicrokernel`, `CubePartialReduceMicrokernel`,
//!   `HypercubeLastArrivalReduceMicrokernel`, `HypercubeAtomicReduceMicrokernel`,
//!   `UnitStridedReduceMicrokernel`, `UnitWalkReduceMicrokernel`,
//!   `UnitPartialsReduceMicrokernel`, `UnitCarrierWriteMicrokernel`,
//!   `UnitLinesWriteMicrokernel`, `UnitRegionWriteMicrokernel`,
//!   `UnitGroupColumnWriteMicrokernel`, `UnitPartialStoreMicrokernel`, and
//!   `ReduceCarrierFamily` (`ValuesReduceCarrierFamily`, `IndexedReduceCarrierFamily`,
//!   `TopKReduceCarrierFamily`, `TopValuesReduceCarrierFamily`).
//! - `radix_top_k`: `CubeRadixTopKMicrokernel`, `HypercubeRadixTopKMicrokernel`, and `OrderKey`.
//! - `zero`: `UnitDirectZeroMicrokernel`.
//! - `map`: `UnitMapMicrokernel`, `UnitStridedCastMicrokernel`, `UnitIndexComposeMicrokernel`,
//!   `PlaneMapMicrokernel`, `PlaneCopyCastMicrokernel`, `CubeMapMicrokernel`,
//!   `CubeRegionMapMicrokernel`, `CubeRegionNvfp4MapMicrokernel`, `CubeTileCastMicrokernel`,
//!   `PrngState`, `LinearFilter`, `CubicFilter`, and `LanczosFilter`.
//! - `row_reduce`: `PlaneRowReduceMicrokernel`, `PlaneRowDotMicrokernel`,
//!   `CubeRowReduceMicrokernel`, and `CubeGroupsRowReduceMicrokernel`.
//! - `window_reduce`: `CubeWindowReduceMicrokernel`.
//! - `fft`: `CubeFftMicrokernel` and `UnitFftMicrokernel`.
//! - `row_store`: `CubeStore`, `OwnerLines`, and `Nvfp4Packing`.
//!
//! A folder per problem, behind its family's feature: what the problem is in its `base`, beside a
//! folder per scope. What every family shares, as the ring a staged walk holds its stages in, is
//! cubek-std's; what the producers of a product's lhs share, how they store their rows, is
//! `row_store`.

#[cfg(feature = "arrival")]
pub mod arrival;
#[cfg(feature = "codebook")]
pub mod codebook;
#[cfg(feature = "dual-contract")]
pub mod dual_contract;
#[cfg(feature = "dual-contract-grad")]
pub mod dual_contract_grad;
#[cfg(feature = "fft")]
pub mod fft;
#[cfg(feature = "map")]
pub mod map;
#[cfg(feature = "matmul")]
pub mod matmul;
#[cfg(feature = "online-softmax-merge")]
pub mod online_softmax_merge;
#[cfg(feature = "radix-top-k")]
pub mod radix_top_k;
#[cfg(feature = "reduce")]
pub mod reduce;
#[cfg(feature = "row-reduce")]
pub mod row_reduce;
#[cfg(feature = "row-store")]
pub mod row_store;
#[cfg(feature = "window-reduce")]
pub mod window_reduce;
#[cfg(feature = "zero")]
pub mod zero;
