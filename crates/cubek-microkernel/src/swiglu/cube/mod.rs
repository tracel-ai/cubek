//! The cube scope: a Region of a product its planes drained into memory, gated by the whole cube.

mod region;
mod region_nvfp4;

pub use crate::row_store::Nvfp4Packing;
pub use region::{CubeRegionSwigluMicrokernel, SwigluBoxBounds};
pub use region_nvfp4::{
    BoundScalar, BoundScalarArgs, BoundScalarExpand, CubeRegionNvfp4SwigluMicrokernel,
    Nvfp4OutputLayout, Nvfp4OutputLayoutArgs, Nvfp4OutputLayoutExpand, RowsNvfp4Layout,
    RowsNvfp4LayoutExpand, RowsNvfp4LayoutLaunch, TileOrderNvfp4Layout, TileOrderNvfp4LayoutExpand,
    TileOrderNvfp4LayoutLaunch,
};
