//! Matrix multiplication kernels on CubeCL.
//!
//! The public entry point is [`Matmul`], configured with a [`MatmulStrategy`].
//! For external autotuners and fused consumers (with the `tiled` feature), the crate also exposes
//! [`MatmulKey`], [`MatmulRace`], [`MatmulCandidate`], [`MatmulPrepared`], [`MatmulSink`],
//! [`MatmulRegion`], [`MatmulRegionPrepared`], [`MatmulDequantizer`], [`MatmulWorkspace`],
//! [`MatmulTensors`], [`MatmulOutputBuffer`], [`PlainTensor`], [`StoredTensor`], [`EncodedRows`],
//! [`TiledRows`], and [`Relayout`].
//!
//! # Examples
//!
//! ```no_run
//! # #[cfg(feature = "tiled")]
//! # {
//! use cubecl::client::Client;
//! use cubek_matmul::{Matmul, MatmulStrategy, PlainTensor, StoredTensor};
//!
//! fn run(client: &Client, lhs: PlainTensor, rhs: PlainTensor, out: PlainTensor) {
//!     Matmul::new(MatmulStrategy::Heuristic)
//!         .execute(client, StoredTensor::plain(lhs), StoredTensor::plain(rhs), out)
//!         .expect("matmul launch");
//! }
//! # }
//! ```

/// The problem, its element types, and the errors either architecture can raise.
pub mod definition;
/// Operand element types descriptor ([`MatmulElements`]).
pub mod elements;
/// Unified error type ([`MatmulError`]).
pub mod error;
/// Public launch entry points (`launch_ref`, `launch_c32_ref`).
pub mod launch;
/// Top-level [`Matmul`] operation facade.
pub mod operation;
/// The contract a multi-level routine implements.
pub mod routine;
/// Strategy and kernel selection types ([`MatmulStrategy`], [`MatmulKernel`]).
pub mod strategy;
/// Autotune key for the multi-level architecture.
#[cfg(feature = "multi-level")]
pub mod tune_key;

#[cfg(feature = "tiled")]
pub mod kernels;
#[cfg(feature = "multi-level")]
pub mod multi_level;
#[cfg(feature = "tiled")]
pub mod tiled;

#[cfg(not(any(feature = "tiled", feature = "multi-level")))]
compile_error!("cubek-matmul needs at least one of the `tiled` and `multi-level` features");

#[cfg(any(feature = "cpu-reference", feature = "benchmarks"))]
pub mod eval;

// Flat public root re-exports.
pub use elements::MatmulElements;
pub use error::MatmulError;
pub use launch::ComplexMatmulOptions;
pub use operation::Matmul;
pub use strategy::{MatmulStrategy, Strategy};

#[cfg(feature = "tiled")]
pub use cubek_std::storage::{Relayout, RelayoutStrategy, StoredLayout};
#[cfg(feature = "tiled")]
pub use kernels::tensor::{
    EncodedRows, Placement, PlainTensor, StoredRead, StoredTensor, StoredTiles, TiledRows,
};
#[cfg(feature = "tiled")]
pub use kernels::{
    CandidateGroup, CubeBlock, CubeShuffleMatmulRoutineSettings,
    CubeShuffleRegionMatmulRoutineSettings, CubeStagedFillerMatmulRoutineSettings,
    CubeStagedIntegerMatmulRoutineSettings, CubeStagedMatmulRoutineSettings,
    CubeStagedRegionMatmulRoutineSettings, CubeStagedRegistersMatmulRoutineSettings,
    CubeStagedTmaStoredMatmulRoutineSettings, CubeStagedWgmmaMatmulRoutineSettings, GridCoverage,
    HypercubeLastArrivalMatmulRoutineSettings, HypercubeShuffleLastArrivalMatmulRoutineSettings,
    MatmulBatching, MatmulCandidate, MatmulDequantizeProblem, MatmulDequantizer, MatmulIndexKey,
    MatmulIndexTable, MatmulKey, MatmulOutputBuffer, MatmulPrepared, MatmulRace, MatmulReading,
    MatmulRegion, MatmulRegionBinding, MatmulRegionOutput, MatmulRegionPrepared, MatmulRegionSpec,
    MatmulRegionStrategy, MatmulRoutineSettings, MatmulSink, MatmulSinkOutput, MatmulTensors,
    MatmulWorkspace, MatmulWorkspaceBytes, MatmulWorkspaceCapacity, OperandKey, OperandKind,
    OperandLayout, PlaneDequantizeMatmulRoutineSettings, PlaneShuffleMatmulRoutineSettings,
    RowGroups, StartAlignment, TensorDequantizer, TileStrips, UnitRegistersMatmulRoutineSettings,
    UnitWholeKMatmulRoutineSettings,
};
#[cfg(feature = "tiled")]
pub use strategy::MatmulKernel;
