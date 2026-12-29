//! The matmul microkernels: the one product, `lhs · rhs`, whichever of its inputs are packed, a
//! folder per scope ([`unit`](mod@unit), [`plane`], [`cube`], [`hypercube`]), each named by
//! algorithm. Beside them, what the product is, which all of them and its kernels read: the
//! [`MatmulWorkItem`], its axes and operands, the [`VectorRegion`](cubecl::tile::VectorRegion) every load of a product fills
//! whole, the [`MatmulMicrokernel`] trait, the [`MatmulDimensionsKind`] a product is stated over,
//! and the [`MatmulStage`] a walk through `K` stages, as many of them in flight as its
//! [`Pipelining`](cubecl::tile::stage::Pipelining) says.

mod base;
pub mod cube;
mod epilogue;
pub mod hypercube;
pub mod plane;
pub mod unit;

pub use base::{
    MATMUL_PACKED_READS_SPLIT, MATMUL_READS_UNCLOSED, MatmulBlocks, MatmulBuffers,
    MatmulDestination, MatmulDim, MatmulDimensions, MatmulDimensionsKind, MatmulLayout,
    MatmulLines, MatmulMicrokernel, MatmulOperand, MatmulOperands, MatmulOutputWrite, MatmulRead,
    MatmulReading, MatmulRows, MatmulRowsKind, MatmulStage, MatmulStagingCount, MatmulStatement,
    MatmulStoredTile, MatmulWorkItem,
};
pub use epilogue::{BiasEpilogue, ContractEpilogue};
