//! Cube-scope pointwise map microkernels: [`CubeMapMicrokernel`] for row-wise bytecode runs,
//! [`CubeRegionMapMicrokernel`] and [`CubeRegionNvfp4MapMicrokernel`] for drained-region maps, and
//! [`CubeTileCastMicrokernel`] for tile-level scaled dequantization casts.

mod base;
mod cast;
mod microkernel;
mod region_bounds;
mod region_map;
mod region_nvfp4_map;
mod settings;

pub use base::CubeMapMicrokernel;
pub use cast::CubeTileCastMicrokernel;
pub use region_bounds::RegionBoxBounds;
pub use region_map::CubeRegionMapMicrokernel;
pub(crate) use region_map::{finite_abs, raise_global_amax};
pub use region_nvfp4_map::CubeRegionNvfp4MapMicrokernel;
pub use settings::CubeMapMicrokernelSettings;
