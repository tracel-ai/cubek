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
mod settings;
mod workspace;

pub use candidate::*;
pub use dense::*;
pub use dequantizer::*;
pub use executor::BLOCK_SCALED_TENSOR_CORES_UNSERVED;
pub(crate) use executor::MatmulExecutor;
pub use key::*;
pub use prepared::{MatmulPrepared, MatmulSink};
pub use race::*;
pub use region::*;
pub use settings::*;
