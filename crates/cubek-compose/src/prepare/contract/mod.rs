//! Contraction stage preparation: windowed convolution contractions and tiled matrix contractions
//! across unit, plane, cube, and hypercube scopes.

pub mod block_scaled;
pub mod cube_shuffle;
pub mod cube_staged;
pub mod cube_staged_registers;
pub mod epilogue;
pub mod hypercube;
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
pub use cube_staged_registers::CubeStagedRegistersContractPreparer;
pub use hypercube::HypercubeContractPreparer;
pub use plane::PlaneContractPreparer;
pub use specs::TiledContractSpecs;
pub use unit::UnitContractPreparer;
pub use windowed::{ContractPreparer, ContractSpecs};
