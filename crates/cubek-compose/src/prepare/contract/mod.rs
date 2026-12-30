//! Contraction stage preparation: windowed convolution contractions and tiled matrix contractions
//! across unit, plane, cube, and hypercube scopes.

pub mod block_scaled;
pub mod cube_shuffle;
pub mod cube_staged;
pub mod cube_staged_integer;
pub mod cube_staged_registers;
pub mod cube_units;
pub mod epilogue;
pub mod hypercube;
pub mod placed_cube;
pub mod plane;
pub mod specs;
pub mod tiled_partitioning;
pub mod tiled_view;
pub mod unit;
pub mod windowed;

#[cfg(test)]
mod tests;

pub use cube_shuffle::CubeShuffleContractPreparer;
pub use cube_staged::CubeStagedContractPreparer;
pub use cube_staged_integer::CubeStagedIntegerContractPreparer;
pub use cube_staged_registers::CubeStagedRegistersContractPreparer;
pub use cube_units::CubeUnitsContractPreparer;
pub use hypercube::HypercubeContractPreparer;
pub use plane::PlaneContractPreparer;
pub use specs::TiledContractSpecs;
pub use unit::UnitContractPreparer;
pub use windowed::{ContractPreparer, ContractSpecs};
