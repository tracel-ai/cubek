use crate::matmul::cube::{CubeStagedMatmulResolved, cube_staged_sum_microkernel};
use cubecl::tile::launch::{LastArrival, ServedDestination};
use cubecl::tile::{StageStorage, Tile, Walk};
use cubecl::{self as cubecl, cube, prelude::*};

/// One cube's part of a box any number of runs share: the cube walks its run of `K` into one sum
/// ([`cube_staged_sum_microkernel`](fn@cube_staged_sum_microkernel)), opened over its slot of the
/// box, and hands it on to `dest` where this run holds the box whole, for the box's last arrival
/// to add up and hand on otherwise ([`LastArrival`]). The inputs are staged as the cube staged
/// microkernel stages them: their outermost scales taken out for the sum, which each part carries
/// as it is parked, and a packed input its planes decode as they load staged as it is stored, its
/// block scales kept beside it.
///
/// # Guarantees
///
/// - Synchronizes the cube (`sync_cube`) after handing on so shared-memory stages and arrival
///   barriers are safe to reuse on the next tile of a run.
#[cube]
pub fn hypercube_staged_last_arrival_microkernel<'a, EA: Numeric, D: ServedDestination>(
    run: Walk,
    a: &Tile,
    b: &Tile,
    merge: LastArrival<'a>,
    dest: &D,
    #[comptime] walk: CubeStagedMatmulResolved,
    #[comptime] storage: StageStorage,
) {
    let slot = merge.tile();
    let (a, a_scale) = a.factor();
    let (b, b_scale) = b.factor();
    let (a, b) = (
        CubeStagedMatmulResolved::as_staged(&a, walk),
        CubeStagedMatmulResolved::as_staged(&b, walk),
    );

    let sum = CubeStagedMatmulResolved::open_sum::<EA>(&slot, &a, &b, walk);
    cube_staged_sum_microkernel(run, &sum, &a, &b, walk, storage);

    let sum = CubeStagedMatmulResolved::drain_sum(sum, walk)
        .mul(&a_scale)
        .mul(&b_scale);
    merge.hand_on::<D>(&sum, dest);
    sync_cube();
}
