//! A cube gating a Region of a product drained into shared memory and quantizing it to packed
//! NVFP4 in registers.

mod base;
mod bound;
mod layout;
mod microkernel;

pub use base::CubeRegionNvfp4SwigluMicrokernel;
pub use bound::{BoundScalar, BoundScalarArgs, BoundScalarExpand};
pub use layout::{
    Nvfp4OutputLayout, Nvfp4OutputLayoutArgs, Nvfp4OutputLayoutExpand, RowsNvfp4Layout,
    RowsNvfp4LayoutExpand, RowsNvfp4LayoutLaunch, TileOrderNvfp4Layout, TileOrderNvfp4LayoutExpand,
    TileOrderNvfp4LayoutLaunch,
};
