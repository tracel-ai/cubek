//! Matrix multiplication on CubeCL: compositional tiled execution over `cubek-compose`, plus
//! legacy `multi-level` kernels isolated under [`multi_level`].

/// Operand element types descriptor ([`MatmulElements`]).
pub mod elements;
/// Unified error type ([`MatmulError`]).
pub mod error;
/// Public launch entry points (`launch_ref`, `launch_c32_ref`) for legacy `multi-level` callers.
#[cfg(feature = "multi-level")]
pub mod launch;
/// Top-level [`Matmul`] operation facade.
pub mod operation;
/// Strategy selection ([`MatmulStrategy`]).
pub mod strategy;

#[cfg(feature = "multi-level")]
pub mod multi_level;
#[cfg(feature = "tiled")]
pub mod tiled;

// Legacy multi-level re-exports kept at crate root under `multi-level` so existing legacy callers
// keep compiling while all implementation files live under `src/multi_level/`.
#[cfg(feature = "multi-level")]
pub use multi_level::routine_contract as routine;
#[cfg(feature = "multi-level")]
pub use multi_level::shared_definition as definition;
#[cfg(feature = "multi-level")]
pub use multi_level::tune_key;

#[cfg(not(any(feature = "tiled", feature = "multi-level")))]
compile_error!("cubek-matmul needs at least one of the `tiled` and `multi-level` features");

#[cfg(any(feature = "cpu-reference", feature = "benchmarks"))]
pub mod eval;

pub use elements::MatmulElements;
pub use error::MatmulError;
#[cfg(feature = "multi-level")]
pub use launch::ComplexMatmulOptions;
pub use operation::Matmul;
pub use strategy::{MatmulStrategy, Strategy};

#[cfg(feature = "tiled")]
pub use cubek_std::tensor::PlainTensor;
#[cfg(feature = "tiled")]
pub use tiled::{
    ComposeStrategy, ComposedOp, ComposedSink, K, M, MATMUL_SHAPE_MISMATCH, MatmulProblem, N,
    PlanSettings, Relayout, execute_tiled, execute_tiled_with_bias,
};
