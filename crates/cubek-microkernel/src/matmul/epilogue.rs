//! Post-contraction epilogue descriptors ([`ContractEpilogue`]) and per-channel bias epilogue
//! applier ([`BiasEpilogueApplier`]).

use cubecl::tile::procedural::{MemoryValues, Procedural};
use cubecl::tile::{Dimension, Partitioning, Region, Tile, TileTensor};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};

use crate::matmul::cube::CubeStagedDrain;

/// Post-contraction epilogue fused immediately after the contraction accumulator drains.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ContractEpilogue {
    /// No epilogue is applied after draining the accumulator.
    #[default]
    None,
    /// Adds a per-channel bias vector indexed along `dim`.
    BiasAdd {
        /// Output channel dimension addressed by the bias vector.
        dim: Dimension,
    },
}

/// Per-channel bias epilogue applier operating over drained cube-staged and plane-window
/// contraction tiles.
///
/// # Assumptions
///
/// - When [`apply_cube_bias`](Self::apply_cube_bias) runs, every cell of `out` in `cube` has been
///   written by the contraction; synchronization is issued automatically when `bias` is present.
/// - When [`apply_plane_bias_in_registers`](Self::apply_plane_bias_in_registers) runs, every plane
///   in the launch reaches the call uniformly, with `inside` distinguishing planes whose box lies
///   within the output bounds.
///
/// # Guarantees
///
/// - Issues no barrier when `bias` is `ComptimeOption::None`.
/// - Adds each channel's bias value to every cell of `out` along the configured channel dimension.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BiasEpilogueApplier {
    #[cube(comptime)]
    channel_dim: Dimension,
}

impl BiasEpilogueApplier {
    /// Creates a bias epilogue applier adding per-channel bias along `channel_dim`.
    pub const fn new(channel_dim: Dimension) -> Self {
        Self { channel_dim }
    }

    /// Returns the output channel dimension addressed by this applier.
    pub const fn channel_dim(&self) -> Dimension {
        self.channel_dim
    }
}

#[cube]
impl BiasEpilogueApplier {
    /// Builds the procedural broadcast [`Tile`] for a 1-D per-channel bias tensor over
    /// `dimensions` within `partitioning`.
    pub fn bias_tile<EO: Float>(
        &self,
        bias: &TileTensor<'_>,
        partitioning: &Partitioning,
        #[comptime] dimensions: Vec<Dimension>,
    ) -> Tile {
        build_bias_tile::<EO>(bias, partitioning, dimensions)
    }

    /// Synchronizes as needed for `drain` and adds `bias` to every plane of `cube` in `out`.
    pub fn apply_cube_bias<EO: Float>(
        &self,
        bias: &ComptimeOption<Tile>,
        out: &Tile,
        cube: &Region,
        #[comptime] drain: CubeStagedDrain,
    ) {
        apply_cube_bias_inner::<EO>(bias, out, cube, drain, comptime!(self.channel_dim));
    }

    /// Synchronizes plane storage uniformly when `bias` is present and adds `bias` to `plane`'s
    /// cells of `out` when `inside` holds.
    pub fn apply_plane_bias_in_registers<EO: Float>(
        &self,
        bias: &ComptimeOption<Tile>,
        out: &Tile,
        plane: &Region,
        inside: bool,
    ) {
        apply_plane_bias_inner::<EO>(bias, out, plane, inside, comptime!(self.channel_dim));
    }
}

#[cube]
fn build_bias_tile<EO: Float>(
    bias: &TileTensor<'_>,
    partitioning: &Partitioning,
    #[comptime] dimensions: Vec<Dimension>,
) -> Tile {
    let values = bias.tile(partitioning).values();
    let space = comptime!(partitioning.space().subspace(&dimensions));
    Procedural::new::<EO, MemoryValues>(space, values).tile_in::<EO>(partitioning)
}

#[cube]
fn wait_for_cube(#[comptime] has_bias: bool) {
    if has_bias {
        sync_storage();
    }
}

#[cube]
fn wait_for_plane(#[comptime] has_bias: bool) {
    if has_bias {
        sync_plane_storage();
    }
}

#[cube]
fn plane_bias_add<EO: Float>(
    bias: &ComptimeOption<Tile>,
    out: &Tile,
    plane: &Region,
    #[comptime] channel_dim: Dimension,
) {
    #[comptime]
    match bias {
        ComptimeOption::Some(bias) => {
            out.at(plane)
                .along(channel_dim)
                .scale_add::<EO>(EO::from_int(1), &bias.at(plane));
        }
        ComptimeOption::None => {}
    }
}

#[cube]
fn apply_cube_bias_inner<EO: Float>(
    bias: &ComptimeOption<Tile>,
    out: &Tile,
    cube: &Region,
    #[comptime] drain: CubeStagedDrain,
    #[comptime] channel_dim: Dimension,
) {
    if comptime!(drain != CubeStagedDrain::EachPlane) {
        wait_for_cube(comptime!(bias.is_some()));
    }
    for plane in cube.planes() {
        wait_for_plane(comptime!(bias.is_some()));
        plane_bias_add::<EO>(bias, out, &plane, channel_dim);
    }
}

#[cube]
fn apply_plane_bias_inner<EO: Float>(
    bias: &ComptimeOption<Tile>,
    out: &Tile,
    plane: &Region,
    inside: bool,
    #[comptime] channel_dim: Dimension,
) {
    wait_for_plane(comptime!(bias.is_some()));
    #[comptime]
    match bias {
        ComptimeOption::Some(_) => {
            if inside {
                plane_bias_add::<EO>(bias, out, plane, channel_dim);
            }
        }
        ComptimeOption::None => {}
    }
}

#[cfg(test)]
mod tests {
    use super::{BiasEpilogueApplier, ContractEpilogue};
    use cubecl::tile::Dimension;

    #[test]
    fn epilogue_variants_and_applier_preserve_channel_dim() {
        const CO: Dimension = Dimension(3);
        let applier = BiasEpilogueApplier::new(CO);
        assert_eq!(applier.channel_dim(), CO);
        assert_eq!(ContractEpilogue::default(), ContractEpilogue::None);
        assert_ne!(
            ContractEpilogue::None,
            ContractEpilogue::BiasAdd { dim: CO }
        );
    }
}
