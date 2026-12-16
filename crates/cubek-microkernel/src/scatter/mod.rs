//! Single-task scatter microkernels (`Unit` and `HypercubeAtomic`) pushing values into indexed
//! positions under a [`Monoid`].

pub mod hypercube_atomic;
pub mod unit;

pub use hypercube_atomic::hypercube_atomic_scatter_microkernel;
pub use unit::unit_scatter_microkernel;
