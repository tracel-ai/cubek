//! Canonical execution-scope routines ([`UnitRoutine`], [`PlaneRoutine`], [`CubeRoutine`],
//! [`HypercubeRoutine`]) and their scope launch kernels.

mod attention;
mod attention_backward;
mod cube;
mod dual_contract;
mod dual_contract_grad;
mod hypercube;
mod packed_route;
mod plane;
mod reduce_input;
mod unit;

pub use cube::{CubeRoutine, cube_composition_kernel};
pub use hypercube::{HypercubeRoutine, hypercube_composition_kernel};
pub use packed_route::PackedTileRoute;
pub use plane::{PlaneRoutine, plane_composition_kernel};
pub use unit::{UnitRoutine, unit_composition_kernel};
