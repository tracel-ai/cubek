//! Cube-scope generic windowed reduction microkernel: every output cell combines its gathered
//! window's taps under a compile-time [`Monoid`](cubecl::tile::Monoid).

mod base;
mod microkernel;
mod settings;

pub use base::CubeWindowReduceMicrokernel;
pub use settings::CubeWindowReduceMicrokernelSettings;
