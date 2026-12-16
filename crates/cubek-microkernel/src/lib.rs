//! Single-task elementary microkernels parameterized by mathematical algebra (`Semiring`,
//! `Monoid`, `ExprTree`, `ReductionAlgebra`) and execution scope (`Unit`, `Plane`, `Cube`).
//!
//! Organized into the five elementary families consumed by `cubek-compose`:
//! - [`contract`]: bilinear `Semiring` contractions
//! - [`map`]: `ExprTree` pointwise maps
//! - [`reduce`]: `ReductionAlgebra` reductions including coupled `OnlineSoftmaxProduct`
//! - [`scan`]: `Monoid` inclusive/exclusive prefix scans
//! - [`scatter`]: `Monoid` indexed scatter-combines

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
