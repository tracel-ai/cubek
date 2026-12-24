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
    /// Whether the finished sum drains into a reused scalar shared-memory box and hands widened
    /// vectorized lines on to `merge` so slot writes, merge reads, and output stores coalesce.
    #[cube(comptime)]
    staged_drain: bool,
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
        let cube = comptime!(self.cube);
        let slot = merge.tile();
        let sum = cube.runtime().matmul_sum::<EA>(run, a, b, &slot, storage);
        if comptime!(self.staged_drain) {
            // Wait for every plane to finish reading the freed stage ring before reusing its
            // shared-memory bytes for the scalar drain box.
            sync_cube();
            let staged = slot.smem_box();
            sum.drained_into(&staged);
            sync_cube();
            let widened = staged.widened();
            let widened_width = widened.vector_size();
            let slot_width = slot.vector_size();
            comptime!(assert_eq!(
                widened_width, slot_width,
                "HypercubeStagedMatmulResolved: widened smem box width should match slot width"
            ));
            merge.hand_on::<D>(&widened, dest);
        } else {
            merge.hand_on::<D>(&sum, dest);
        }
        sync_cube();
    }
}

impl HypercubeStagedMatmulResolved {
    /// The walk of a hypercube whose cubes each walk `cube`.
    pub(crate) fn new(cube: CubeStagedMatmulResolved, staged_drain: bool) -> Self {
        Self { cube, staged_drain }
    }

    /// This walk draining fragments directly into `merge` without a shared-memory staging box.
    pub fn without_staged_drain(self) -> Self {
        Self {
            staged_drain: false,
            ..self
        }
    }

    /// Whether this walk drains fragments through a reused shared-memory box for coalesced
    /// vectorized `LastArrival` handoff.
    pub fn uses_staged_drain(&self) -> bool {
        self.staged_drain
    }
}
