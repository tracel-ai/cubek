//! Scope-prefixed tunable settings: [`UnitCompositionSettings`], [`PlaneCompositionSettings`],
//! [`PlaneContractSettings`], [`CubeCompositionSettings`], [`CubeContractSettings`],
//! [`CubeRowReduceMode`], [`CubeTopKMethod`], [`HypercubeCompositionSettings`],
//! [`HypercubeReduceMode`], and [`ScopeSettings`].

mod cube;
mod hypercube;
mod plane;
mod scope;
mod unit;

pub use cube::{CubeCompositionSettings, CubeContractSettings, CubeRowReduceMode, CubeTopKMethod};
pub use hypercube::{HypercubeCompositionSettings, HypercubeReduceMode};
pub use plane::{PlaneCompositionSettings, PlaneContractSettings};
pub use scope::ScopeSettings;
pub use unit::UnitCompositionSettings;
