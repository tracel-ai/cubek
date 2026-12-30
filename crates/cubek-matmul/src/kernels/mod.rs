//! Matmul kernels built on the tile-DSL microkernels in [`cubek_microkernel::matmul`].

pub mod tensor;

mod candidate;
mod dense;
mod dequantizer;
mod executor;
mod key;
mod no_dequantizer;
mod prepared;
mod problem_describer;
mod race;
mod region;
mod region_prepared;
mod setting_launcher;
mod settings;
mod sink;
mod workspace_sizer;

pub use candidate::*;
pub use dense::*;
pub use dequantizer::*;
pub use executor::BLOCK_SCALED_TENSOR_CORES_UNSERVED;
pub(crate) use executor::MatmulExecutor;
pub use key::*;
pub(crate) use no_dequantizer::NoTensorDequantizer;
pub use prepared::MatmulPrepared;
pub use race::*;
pub use region::{MatmulRegion, MatmulRegionStrategy};
pub use region_prepared::MatmulRegionPrepared;
pub use settings::*;
pub use sink::MatmulSink;
