//! The cube scope: a cube's rows, each run of one dealt across a group of its units, and a Region
//! of a product its planes drained into memory, gated by the whole cube.

mod base;
mod microkernel;
mod nvfp4_packing;
mod region;
mod region_nvfp4;
mod settings;

pub use base::CubeSwigluMicrokernel;
pub use nvfp4_packing::Nvfp4Packing;
pub use region::{CubeRegionSwigluMicrokernel, SwigluBoxBounds};
pub use region_nvfp4::{
    BoundScalar, BoundScalarArgs, BoundScalarExpand, CubeRegionNvfp4SwigluMicrokernel,
    Nvfp4OutputLayout, Nvfp4OutputLayoutArgs, Nvfp4OutputLayoutExpand, RowsNvfp4Layout,
    RowsNvfp4LayoutExpand, RowsNvfp4LayoutLaunch, TileOrderNvfp4Layout, TileOrderNvfp4LayoutExpand,
    TileOrderNvfp4LayoutLaunch,
};
pub use settings::CubeSwigluMicrokernelSettings;
