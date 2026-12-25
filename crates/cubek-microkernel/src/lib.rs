//! The microkernels every kernel family is built from. What a microkernel and its scope are, and
//! the [`Microkernel`](cubek_std::microkernel::Microkernel) trait and estimate every one shares,
//! are cubek-std's ([`microkernel`](cubek_std::microkernel)). Beyond a smaller scope's, a
//! microkernel here may be built from microkernels of another problem: an attention scores its
//! keys with a matmul microkernel.
//!
//! Nothing here is launched. A kernel places microkernels over a grid, binds its tensors and
//! launches; the kernels are their family's crate's (`cubek-matmul`'s, `cubek-attention`'s,
//! `cubek-reduce`'s, `cubek-rms-norm`'s and `cubek-swiglu`'s `kernels`).
//!
//! Each family's public facades, behind its feature:
//!
//! - `arrival`: `HypercubeArrivalGate`.
//! - `matmul`: `UnitRegistersMatmulMicrokernel`, `PlaneFragmentMatmulMicrokernel`,
//!   `PlaneShuffleMatmulMicrokernel`, `PlaneWindowMatmulMicrokernel`,
//!   `CubeStagedMatmulMicrokernel`, `CubeStagedIntegerMatmulMicrokernel`,
//!   `CubeShuffleMatmulMicrokernel`, `HypercubeStagedMatmulMicrokernel`,
//!   `CubeStagedMatmulResolved`, `CubeStagedIntegerMatmulResolved`, `CubeShuffleMatmulResolved`,
//!   `HypercubeStagedMatmulResolved`, and `MatmulMicrokernel`.
//! - `attention`: `UnitAttentionMicrokernel`, `PlaneFragmentAttentionMicrokernel`,
//!   `PlaneShuffleAttentionMicrokernel`, `CubeStagedAttentionMicrokernel`,
//!   `CubeStagedRegistersAttentionMicrokernel`, `CubeStagedIntegerAttentionMicrokernel`,
//!   `CubeUnstagedAttentionMicrokernel`, `HypercubeStagedAttentionMicrokernel`,
//!   `HypercubeUnstagedAttentionMicrokernel`, `VisibleKeys`, `StepBias`, and `AttentionMicrokernel`.
//! - `split_keys_merge`: `PlaneSplitKeysMergeMicrokernel` and
//!   `HypercubeSplitKeysMergeMicrokernel`.
//! - `attention_backward`: `PlaneDeltaMicrokernel`, `UnitKeyGradientMicrokernel`,
//!   `PlaneKeyGradientMicrokernel`, `CubeKeyGradientMicrokernel`,
//!   `HypercubeKeyGradientMicrokernel`, `UnitQueryGradientMicrokernel`,
//!   `PlaneQueryGradientMicrokernel`, and `CubeQueryGradientMicrokernel`.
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
//! - `zero`: `UnitDirectZeroMicrokernel`.
//! - `rms_norm`: `CubeGroupsRmsNormMicrokernel`.
//! - `swiglu`: `CubeRegionSwigluMicrokernel` and
//!   `CubeRegionNvfp4SwigluMicrokernel` (quantizing to `Nvfp4Packing`).
//! - `map`: `CubeMapMicrokernel`.
//! - `row_reduce`: `PlaneRowReduceMicrokernel`, `CubeRowReduceMicrokernel`, and
//!   `CubeGroupsRowReduceMicrokernel`.
//! - `row_store`: `CubeStore` and `OwnerLines`.
//! - `interpolate`: `CubeInterpolateMicrokernel`.
//! - `window_reduce`: `CubeWindowReduceMicrokernel`.
//! - `random`: `Distribution`, `PrngState`, `UnitRandomMicrokernel`, and `PlaneRandomMicrokernel`.
//!
//! A folder per problem, behind its family's feature: what the problem is in its `base`, beside a
//! folder per scope. What every family shares, as the ring a staged walk holds its stages in, is
//! cubek-std's; what the producers of a product's lhs share, how they store their rows, is
//! `row_store`.

#[cfg(feature = "arrival")]
pub mod arrival;
#[cfg(feature = "attention")]
pub mod attention;
#[cfg(feature = "attention-backward")]
pub mod attention_backward;
#[cfg(feature = "interpolate")]
pub mod interpolate;
#[cfg(feature = "map")]
pub mod map;
#[cfg(feature = "matmul")]
pub mod matmul;
#[cfg(feature = "random")]
pub mod random;
#[cfg(feature = "reduce")]
pub mod reduce;
#[cfg(feature = "rms-norm")]
pub mod rms_norm;
#[cfg(feature = "row-reduce")]
pub mod row_reduce;
#[cfg(feature = "row-store")]
pub mod row_store;
#[cfg(feature = "matmul")]
mod small_integer;
#[cfg(feature = "split-keys-merge")]
pub mod split_keys_merge;
#[cfg(feature = "swiglu")]
pub mod swiglu;
#[cfg(feature = "window-reduce")]
pub mod window_reduce;
#[cfg(feature = "zero")]
pub mod zero;
