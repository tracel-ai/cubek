//! Compile-time [`TileTable`] mapping each [`ValueId`] of a [`MicrokernelComposition`] to its
//! region-scoped [`Tile`] during CubeCL expansion.

use cubecl::prelude::*;
use cubecl::tile::{Partitioning, Region, Space, StageStorage, Tile, TileTensor};

use crate::plan::TileBinding;
use crate::problem::ValueId;

/// Compile-time table holding the live [`Tile`]s for every [`ValueId`] of one active region.
///
/// Exists purely during CubeCL expansion: every lookup resolves at compile time to the
/// underlying SSA tile with zero GPU runtime overhead.
#[derive(CubeType)]
pub struct TileTable {
    tiles: Sequence<Tile>,
    scalars: Sequence<f32>,
}

#[cube]
impl TileTable {
    /// Open a [`TileTable`] for `region`, windowing every external input and output to `region`
    /// and allocating any fused intermediate tiles over `region_space`'s subspace.
    #[allow(
        clippy::needless_range_loop,
        reason = "cube #[unroll] loops require integer range iteration"
    )]
    pub fn open_region(
        inputs: &Sequence<TileTensor<'_>>,
        outputs: &mut Sequence<TileTensor<'_>>,
        scalars: &Sequence<f32>,
        partitioning: &Partitioning,
        region: &Region,
        #[comptime] region_space: Space,
        #[comptime] bindings: Vec<TileBinding>,
    ) -> TileTable {
        let mut tiles = Sequence::<Tile>::new();
        let count = comptime!(bindings.len());

        #[unroll]
        for i in 0..count {
            let binding = comptime!(bindings[i].clone());
            match comptime!(binding) {
                TileBinding::Input(idx) => {
                    tiles.push(inputs.index(idx).tile(partitioning).at(region));
                }
                TileBinding::Output(idx) => {
                    tiles.push(outputs.index_mut(idx).tile_mut(partitioning).at(region));
                }
                TileBinding::Intermediate {
                    dimensions,
                    elem,
                    residency: _,
                } => {
                    let sub_space = comptime!(region_space.subspace(&dimensions));
                    let define!(Elem) = elem;
                    tiles.push(Tile::shared::<Elem>(sub_space, StageStorage::STRIDED));
                }
            }
        }

        TileTable {
            tiles,
            scalars: scalars.clone(),
        }
    }

    /// Borrow the tile at `id`.
    pub fn tile(&self, #[comptime] id: ValueId) -> &Tile {
        self.tiles.index(comptime!(usize::from(id.0)))
    }

    /// Mutably borrow the tile at `id`.
    pub fn tile_mut(&mut self, #[comptime] id: ValueId) -> &mut Tile {
        self.tiles.index_mut(comptime!(usize::from(id.0)))
    }

    /// Clone the tile at `id`.
    pub fn tile_cloned(&self, #[comptime] id: ValueId) -> Tile {
        self.tiles.index(comptime!(usize::from(id.0))).clone()
    }

    /// Borrow runtime scalar parameters.
    pub fn scalars(&self) -> &Sequence<f32> {
        &self.scalars
    }
}
