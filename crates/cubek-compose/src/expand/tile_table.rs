//! Compile-time [`TileTable`] mapping each [`ValueId`] of a [`KernelPlan`](crate::plan::KernelPlan)
//! to its region-scoped [`Tile`] during CubeCL expansion.

use cubecl::prelude::*;
use cubecl::tile::{Partitioning, Region, StageStorage, Tile, TileTensor};

use crate::plan::TileBinding;
use crate::problem::ValueId;

/// Compile-time table holding the live [`Tile`]s for every [`ValueId`] of one active region.
///
/// # Assumptions
///
/// Every [`ValueId`] looked up through [`TileTable::tile`], [`TileTable::tile_mut`], or
/// [`TileTable::tile_cloned`] is within `0..bindings.len()`.
///
/// # Guarantees
///
/// Every tile lookup resolves at CubeCL expansion time with zero GPU runtime dispatch.
#[derive(CubeType)]
pub struct TileTable {
    /// Live region tiles indexed by `ValueId` (Position Usage).
    tiles: Sequence<Tile>,
    /// Runtime scalar parameters indexed by `ScalarId` (Position Usage).
    scalars: Sequence<f32>,
}

#[cube]
fn bind_one_tile(
    inputs: &Sequence<TileTensor<'_>>,
    outputs: &mut Sequence<TileTensor<'_>>,
    partitioning: &Partitioning,
    region: &Region,
    #[comptime] binding: TileBinding,
) -> Tile {
    match comptime!(binding) {
        TileBinding::Input(idx) => inputs.index(idx).tile(partitioning).at(region),
        TileBinding::Output(idx) => outputs.index_mut(idx).tile_mut(partitioning).at(region),
        TileBinding::Intermediate { space, elem } => allocate_shared_tile(space, elem),
        TileBinding::OutputBox(idx) => outputs.index(idx).tile(partitioning).at(region).smem_box(),
        // Virtual intermediates are never read; reuse output[0] handle with zero smem allocation.
        TileBinding::Virtual => outputs.index(0usize).tile(partitioning).at(region),
    }
}

#[cube]
fn allocate_shared_tile(
    #[comptime] space: cubecl::tile::Space,
    #[comptime] elem: cubecl::ir::ElemType,
) -> Tile {
    let define!(Elem) = elem;
    Tile::shared::<Elem>(space, StageStorage::STRIDED)
}

#[cube]
impl TileTable {
    /// Open a [`TileTable`] for `region`, windowing external inputs/outputs and allocating any
    /// fused shared-memory intermediates declared in `bindings`.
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
        #[comptime] bindings: Vec<TileBinding>,
    ) -> TileTable {
        let mut tiles = Sequence::<Tile>::new();
        let count = comptime!(bindings.len());

        #[unroll]
        for i in 0..count {
            let binding = comptime!(bindings[i].clone());
            tiles.push(bind_one_tile(inputs, outputs, partitioning, region, binding));
        }

        TileTable {
            tiles,
            scalars: scalars.clone(),
        }
    }

    /// Borrow the region-scoped tile for `id`.
    pub fn tile(&self, #[comptime] id: ValueId) -> &Tile {
        self.tiles.index(comptime!(usize::from(id.0)))
    }

    /// Mutably borrow the region-scoped tile for `id`.
    pub fn tile_mut(&mut self, #[comptime] id: ValueId) -> &mut Tile {
        self.tiles.index_mut(comptime!(usize::from(id.0)))
    }

    /// Clone the lightweight `Tile` handle for `id`.
    pub fn tile_cloned(&self, #[comptime] id: ValueId) -> Tile {
        self.tiles.index(comptime!(usize::from(id.0))).clone()
    }

    /// Borrow the launch's runtime `f32` scalar sequence.
    pub fn scalars(&self) -> &Sequence<f32> {
        &self.scalars
    }
}
