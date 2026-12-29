//! Matrix multiplication kernels on CubeCL.
//!
//! The public entry point is [`Matmul`], configured with a [`MatmulStrategy`].
//! For external autotuners and fused consumers, the crate also exposes
//! [`MatmulKey`], [`MatmulRace`], [`MatmulCandidate`], [`MatmulPrepared`], [`MatmulSink`],
//! [`MatmulRegion`], [`MatmulRegionPrepared`], [`MatmulDequantizer`], [`MatmulWorkspace`],
//! [`MatmulTensors`], [`MatmulOutputBuffer`], [`PlainTensor`], [`StoredTensor`], [`EncodedRows`],
//! [`TiledRows`], and [`Relayout`].
//!
//! # Examples
//!
//! ```no_run
//! use cubecl::client::Client;
//! use cubek_matmul::{Matmul, MatmulStrategy, PlainTensor, StoredTensor};
//!
//! fn run(client: &Client, lhs: PlainTensor, rhs: PlainTensor, out: PlainTensor) {
//!     Matmul::new(MatmulStrategy::Heuristic)
//!         .execute(client, StoredTensor::plain(lhs), StoredTensor::plain(rhs), out)
//!         .expect("matmul launch");
//! }
//! ```

/// The problem, its element types, and the errors a launch can raise.
pub mod definition;
/// Operand element types descriptor ([`MatmulElements`]).
pub mod elements;
/// Unified error type ([`MatmulError`]).
pub mod error;
/// Public launch entry points (`launch_ref`, `launch_c32_ref`).
pub mod launch;
/// Top-level [`Matmul`] operation facade.
pub mod operation;
/// Strategy and kernel selection types ([`MatmulStrategy`], [`MatmulKernel`]).
pub mod strategy;

pub mod kernels;
pub mod tiled;

#[cfg(any(feature = "cpu-reference", feature = "benchmarks"))]
pub mod eval;

// Flat public root re-exports.
pub use elements::MatmulElements;
pub use error::MatmulError;
pub use launch::ComplexMatmulOptions;
pub use operation::Matmul;
pub use strategy::{MatmulStrategy, Strategy};

pub use cubek_std::storage::{Relayout, RelayoutStrategy, StoredLayout};
pub use kernels::tensor::{
    EncodedRows, Placement, PlainTensor, StoredRead, StoredTensor, StoredTiles, TiledRows,
};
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
pub use strategy::MatmulKernel;
