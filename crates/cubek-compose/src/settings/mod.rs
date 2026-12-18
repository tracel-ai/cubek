//! Scope-prefixed tunable settings: [`UnitCompositionSettings`], [`PlaneCompositionSettings`],
//! [`CubeCompositionSettings`], [`HypercubeCompositionSettings`], and [`ScopeSettings`].

mod cube;
mod hypercube;
mod plane;
mod scope;
mod unit;

pub use cube::{CubeCompositionSettings, CubeRowNormMode};
pub use hypercube::{HypercubeCompositionSettings, HypercubeReduceMode};
pub use plane::PlaneCompositionSettings;
pub use scope::ScopeSettings;
pub use unit::UnitCompositionSettings;
