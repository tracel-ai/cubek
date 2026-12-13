use cubecl::tile::launch::{Destination, DestinationLaunch};
use cubecl::tile::{Partitioning, Tile, TileTensor, TileTensorLaunch};
use cubecl::{self as cubecl, cube, prelude::*};

/// A packed output a producer's cubes encode their rows into
/// ([`CubeStore`](crate::row_store::CubeStore)): bound as one tile of its words under their block
/// scales, as a product reads its packed lhs.
///
/// # Guarantees
///
/// - A launch serves each cube the tile of the output its partitioning places, nothing allocated.
pub struct EncodedDestination;

#[cube]
impl Destination for EncodedDestination {
    type Arg<E: Numeric> = TileTensor<'static>;
    type Served<E: Numeric> = Tile;

    fn serve<E: Numeric, V: Size>(arg: &mut Self::Arg<E>, partitioning: &Partitioning) -> Tile {
        arg.tile_mut(partitioning)
    }
}

impl DestinationLaunch for EncodedDestination {
    type Operand = TileTensorLaunch;

    fn arg<E: Numeric>(operand: TileTensorLaunch) -> TileTensorLaunch {
        operand
    }
}
