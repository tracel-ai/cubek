//! Single-task elementary microkernels parameterized by mathematical algebra (`Semiring`, `Monoid`,
//! `ExprTree`, `ReductionAlgebra`) and execution scope (`Unit`, `Plane`, `Cube`, `Hypercube`).
//!
//! Organized strictly into the five elementary families consumed by `cubek-compose`:
//! - [`contract`]: bilinear `Semiring` contractions (`UnitRegisters`, `PlaneShuffle`, `PlaneFragment`)
//! - [`map`]: `ExprTree` pointwise maps (`Unit`, `Plane`, `Cube`)
//! - [`reduce`]: `ReductionAlgebra` reductions including coupled `OnlineSoftmaxProduct` (`Unit`, `Plane`, `Cube`)
//! - [`scan`]: `Monoid` inclusive/exclusive prefix scans (`Unit`, `Plane`, `Cube`)
//! - [`scatter`]: `Monoid` indexed scatter-combines (`Unit`, `Hypercube`)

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
