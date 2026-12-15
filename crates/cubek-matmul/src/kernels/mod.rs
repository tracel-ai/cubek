//! Matmul kernels built on the tile-DSL microkernels in [`cubek_microkernel::matmul`].

pub mod tensor;

mod candidate;
mod dense;
mod dequantizer;
mod executor;
mod key;
mod prepared;
mod race;
mod region;
mod region_prepared;
mod settings;
mod sink;
mod workspace_sizer;

pub use candidate::*;
pub use dense::*;
pub use dequantizer::*;
pub use executor::BLOCK_SCALED_TENSOR_CORES_UNSERVED;
pub(crate) use executor::{MatmulExecutor, NoTensorDequantizer};
pub use key::*;
pub use prepared::MatmulPrepared;
pub use race::*;
pub use region::*;
pub use region_prepared::MatmulRegionPrepared;
pub use settings::*;
pub use sink::MatmulSink;
