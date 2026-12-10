//! Reductions on CubeCL's tile stack: a tensor of any rank reduced along one dimension by a sum,
//! product, mean, extremum, logical flag, or top-k, writing values, indices, or both.
//!
//! # Entry points
//!
//! - [`Reduce`]: top-level reduction facade configured with a [`ReduceStrategy`] (heuristic or a
//!   pinned [`ReduceKernel`]) and optional caller-owned [`ReduceWorkspace`].
//! - [`ReduceTensors`]: validated tensor operands (buffer or unbound fused-input geometry) shared
//!   across direct execution and autotuning.
//! - [`ReduceCandidate`]: one routine setting exposed for external autotuners, keyed by
//!   [`ReduceKey`].
//! - [`ReducePrepared`]: launch configuration and analytical performance estimate prepared by a
//!   [`ReduceCandidate`] for a [`ReduceKey`].
//! - Under the `benchmarks` feature, `eval::benchmarks::ReduceCategory` exposes the benchmark
//!   catalogue and reference verifier.
//!
//! # Examples
//!
//! ```no_run
//! use cubecl::prelude::*;
//! use cubek_reduce::{
//!     Reduce, ReduceCandidate, ReduceElements, ReduceKey, ReduceOperation, ReduceStrategy,
//!     ReduceTensors,
//! };
//! use cubek_std::Hardware;
//!
//! fn run(client: &Client, input: TensorBinding, output: TensorBinding) {
//!     let elements = ReduceElements::for_operation(
//!         ReduceOperation::Sum,
//!         f32::elem_type_native(),
//!         None,
//!     );
//!     let tensors = ReduceTensors::new(client, input, output, 1, ReduceOperation::Sum, elements)
//!         .expect("valid reduction domain");
//!     let key = ReduceKey::from(&tensors);
//!     let hw = Hardware::from_client(client);
//!     let _prepared: Vec<_> = ReduceCandidate::list(&hw)
//!         .into_iter()
//!         .filter_map(|candidate| candidate.prepared(&key))
//!         .collect();
//!     Reduce::new(ReduceStrategy::Heuristic)
//!         .launch(tensors)
//!         .expect("reduction launches");
//! }
//! ```

mod error;
mod kernels;

#[cfg(feature = "benchmarks")]
pub mod eval;

#[cfg(all(not(feature = "benchmarks"), test))]
mod eval;

pub use cubek_microkernel::reduce::ReduceOperation;
pub use error::ReduceError;
pub use kernels::{
    Reduce, ReduceCandidate, ReduceElements, ReduceKernel, ReduceKey, ReduceOutputMode,
    ReducePrepared, ReduceStrategy, ReduceTensors, ReduceWorkspace, ReduceWorkspaceBytes,
    UNBOUND_LINES_NARROWER,
};
