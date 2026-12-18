//! Cube-scope generic pointwise map microkernel: each unit group owns a run of a row, reading
//! hoisted flat input views and writing through [`CubeStore`](crate::row_store::CubeStore).

mod base;
mod microkernel;
mod settings;

pub use base::CubeMapMicrokernel;
pub use settings::CubeMapMicrokernelSettings;
