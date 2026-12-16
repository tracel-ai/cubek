//! Single-task elementary microkernels parameterized by mathematical algebra (`Semiring`,
//! `Monoid`, `ExprTree`, `ReductionAlgebra`) and execution scope (`Unit`, `Plane`, `Cube`).
//!
//! Organized into the five elementary families consumed by `cubek-compose`:
//! - [`contract`]: bilinear `Semiring` contractions ([`contract::UnitRegistersContractMicrokernel`],
//!   [`contract::PlaneShuffleContractMicrokernel`], [`contract::PlaneFragmentContractMicrokernel`],
//!   [`contract::CubeStagedContractMicrokernel`])
//! - [`map`]: `ExprTree` pointwise maps ([`map::MapMicrokernel`])
//! - [`reduce`]: `ReductionAlgebra` reductions ([`reduce::ReduceMicrokernel`],
//!   [`reduce::CubeFlashAttentionMicrokernel`])
//! - [`scan`]: `Monoid` inclusive/exclusive prefix scans ([`scan::ScanMicrokernel`])
//! - [`scatter`]: `Monoid` indexed scatter-combines ([`scatter::UnitScatterMicrokernel`])

mod indexing;

#[cfg(feature = "contract")]
pub mod contract;
#[cfg(feature = "map")]
pub mod map;
#[cfg(feature = "reduce")]
pub mod reduce;
#[cfg(feature = "scan")]
pub mod scan;
#[cfg(feature = "scatter")]
pub mod scatter;
