//! Where a producer of rows writes them: as computed, packed under block scales along each row, or
//! as 8-bit floats under one scale a row, in the form the lhs of a product reads ([`RowStore`]).
//!
//! The RMS norm and the SwiGLU gate are the producers. Both write a row a line at a time from the
//! registers of the units that own it ([`OwnerLines`]), and a cube's owners write through one
//! [`CubeStore`]: straight into the output, or into a stage of the cube's box that the cube encodes
//! into the encoded output once every owner has written ([`EncodedDestination`]). So a producer
//! has no encoding twin: the same walk writes any of them, and what the output is decides which.
//!
//! A plain store writes its rows wherever its output's binding lays them: in rows, or in the
//! storage tiles a product reads its operand from, the tiling riding the binding, so nothing is
//! relaid out after.

mod base;
mod bound;
mod cube_store;
mod encoded_destination;
mod nvfp4_output_layout;
mod nvfp4_packing;
mod owner_lines;
mod run_share;

pub use base::{CubeStage, OwnerMemory, PACKED_STORE_UNSERVED, ROWS, RowStore, WIDTH};
pub use bound::{BoundScalar, BoundScalarArgs, BoundScalarExpand};
pub use cube_store::CubeStore;
pub use encoded_destination::EncodedDestination;
pub use nvfp4_output_layout::{
    Nvfp4OutputLayout, Nvfp4OutputLayoutArgs, Nvfp4OutputLayoutExpand, RowsNvfp4Layout,
    RowsNvfp4LayoutExpand, RowsNvfp4LayoutLaunch, TileOrderNvfp4Layout, TileOrderNvfp4LayoutExpand,
    TileOrderNvfp4LayoutLaunch,
};
pub use nvfp4_packing::Nvfp4Packing;
pub use owner_lines::OwnerLines;
pub use run_share::RunShare;
#[cfg(any(feature = "map", feature = "row-reduce"))]
pub(crate) use run_share::run_holds_line;
