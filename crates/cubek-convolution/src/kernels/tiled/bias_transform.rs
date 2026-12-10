//! Per-channel convolution bias as a composable [`TileTransform`]: [`BiasTransform`].

use cubecl::tile::launch::{TileTransform, TileTransformLaunch};
use cubecl::tile::procedural::{MemoryValues, Procedural};
use cubecl::tile::{Dimension, Partitioning, Region, Tile, TileTensor, TileTensorLaunch};
use cubecl::{self as cubecl, cube, prelude::*};

/// A [`TileTransform`] adding per-channel convolution bias to each finished output tile in
/// registers, local memory, or shared scratch before any downstream transform or [`Destination`]
/// consumes it.
///
/// # Assumptions
///
/// - The bias buffer length equals the convolution's output channel extent and resides on the
///   launch device.
///
/// # Guarantees
///
/// - Per-channel bias addition executes before any downstream [`TileTransform`] or
///   [`Destination`](cubecl::tile::launch::Destination) consumes the tile, without reading back
///   from global memory.
pub struct BiasTransform;

/// Device launch argument for [`BiasTransform`].
#[derive(CubeType, CubeLaunch)]
pub struct BiasTransformArg {
    pub bias: TileTensor<'static>,
    #[cube(comptime)]
    pub dimensions: Vec<Dimension>,
}

/// Host operand preparing a [`BiasTransform`] launch argument.
pub struct BiasTransformOperand {
    pub bias: TileTensorLaunch,
    pub dimensions: Vec<Dimension>,
}

#[cube]
impl TileTransform for BiasTransform {
    type Arg<E: Numeric> = BiasTransformArg;
    type Served<E: Numeric> = Tile;

    fn serve<E: Numeric, V: Size>(
        arg: &mut Self::Arg<E>,
        partitioning: &Partitioning,
    ) -> Self::Served<E> {
        let values = arg.bias.tile(partitioning).values();
        let space = comptime!(partitioning.space().subspace(&arg.dimensions));
        Procedural::new::<E, MemoryValues>(space, values).tile_in::<E>(partitioning)
    }

    fn apply<E: Numeric>(served: &mut Self::Served<E>, at: &Region, sum: &Tile) -> Tile {
        sum.add_procedural(&served.at(at))
    }
}

impl TileTransformLaunch for BiasTransform {
    type Operand = BiasTransformOperand;

    fn arg<E: Numeric>(operand: Self::Operand) -> BiasTransformArgLaunch {
        BiasTransformArgLaunch::new(operand.bias, operand.dimensions)
    }
}
