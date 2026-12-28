//! SwiGLU: standalone (`silu(gate) ⊙ up`) and fused gated-matmul (`silu(lhs · gate) ⊙ (lhs · up)`)
//! operations routed through `cubek-compose`.
//!
//! Public entry-point facades live in [`kernels`]:
//! - Standalone SwiGLU: [`kernels::SwigluCandidate`], [`kernels::SwigluPrepared`], and
//!   [`kernels::SwigluTensors`].
//! - Fused gated-matmul SwiGLU: [`kernels::GatedCandidate`], [`kernels::GatedPrepared`], and
//!   [`kernels::GatedProductSink`].

#[cfg(feature = "benchmarks")]
pub mod eval;
pub mod kernels;
