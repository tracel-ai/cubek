//! Scope-prefixed tunable settings: [`UnitCompositionSettings`], [`PlaneCompositionSettings`],
//! [`CubeCompositionSettings`], [`CubeRowReduceMode`], [`HypercubeCompositionSettings`],
//! [`HypercubeReduceMode`], and [`ScopeSettings`].

mod cube;
mod hypercube;
mod plane;
mod scope;
mod unit;

pub use cube::{CubeCompositionSettings, CubeRowReduceMode};
pub use hypercube::{HypercubeCompositionSettings, HypercubeReduceMode};
pub use plane::PlaneCompositionSettings;
pub use scope::ScopeSettings;
pub use unit::UnitCompositionSettings;
