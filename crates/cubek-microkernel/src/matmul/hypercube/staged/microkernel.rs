use crate::matmul::cube::CubeStagedMatmulResolved;
use cubecl::tile::launch::{LastArrival, ServedDestination};
use cubecl::tile::{StageStorage, Tile, Walk};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};

/// A hypercube microkernel as its kernel runs it: its cubes' walk, resolved
/// ([`HypercubeStagedMatmulResolution`](super::HypercubeStagedMatmulResolution)).
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HypercubeStagedMatmulResolved {
    /// What each cube walks.
    #[cube(comptime)]
    cube: CubeStagedMatmulResolved,
}

#[cube]
impl HypercubeStagedMatmulResolved {
    /// One cube's part of a box any number of runs share: the cube walks its run of `K` into one
    /// sum ([`CubeStagedMatmulResolved::matmul_sum`]), opened over its slot of the box, and hands
    /// it on to `dest` where this run holds the box whole, for the box's last arrival to add up and
    /// hand on otherwise ([`LastArrival`]). The inputs are staged as the cube staged microkernel
    /// stages them: their outermost scales taken out for the sum, which each part carries as it is
    /// parked, and a packed input its planes decode as they load staged as it is stored, its block
    /// scales kept beside it.
    ///
    /// # Assumptions
    ///
    /// - Every unit of the cube calls it with the same `run`, `merge` and `storage`.
    ///
    /// # Guarantees
    ///
    /// - Synchronizes the cube (`sync_cube`) after handing on so shared-memory stages and arrival
    ///   barriers are safe to reuse on the next tile of a run.
    pub fn matmul<'a, EA: Numeric, D: ServedDestination>(
        &self,
        run: Walk,
        a: &Tile,
        b: &Tile,
        merge: LastArrival<'a>,
        dest: &D,
        #[comptime] storage: StageStorage,
    ) {
        let walk = comptime!(self.cube);
        let slot = merge.tile();
        let (a, a_scale) = a.factor();
        let (b, b_scale) = b.factor();
        let (a, b) = (
            CubeStagedMatmulResolved::as_staged(&a, walk),
            CubeStagedMatmulResolved::as_staged(&b, walk),
        );

        let sum = CubeStagedMatmulResolved::open_sum::<EA>(&slot, &a, &b, walk);
        walk.runtime().matmul_sum(run, &sum, &a, &b, storage);

        let sum = CubeStagedMatmulResolved::drain_sum(sum, walk)
            .mul(&a_scale)
            .mul(&b_scale);
        merge.hand_on::<D>(&sum, dest);
        sync_cube();
    }
}

impl HypercubeStagedMatmulResolved {
    /// The walk of a hypercube whose cubes each walk `cube`.
    pub(crate) fn new(cube: CubeStagedMatmulResolved) -> Self {
        Self { cube }
    }
}
