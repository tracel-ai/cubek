use super::base::{CubeMeet, CubeShuffleMatmulMicrokernel};
use crate::matmul::plane::plane_shuffle_microkernel;
use crate::matmul::{MatmulOperands, MatmulRead};
use cubecl::tile::launch::{ServedDestination, ServedDestinationExpand};
use cubecl::tile::{Region, Semiring, SoftwareMatmul, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// The body of [`CubeShuffleMatmulMicrokernel::matmul`]: its planes meet as
/// [`meet`](CubeShuffleMatmulMicrokernel::meet) says. Two levels under the cube: its planes,
/// each walking its run of the steps along [`split`](CubeShuffleMatmulMicrokernel::split), then
/// their units. Each plane's drain merges its units' partials across the plane, then adds into
/// the accumulator.
#[cube]
pub fn cube_shuffle_microkernel<EA: Numeric, D: ServedDestination>(
    cube: &Region,
    dest: &D,
    a: &Tile,
    b: &Tile,
    #[comptime] microkernel: CubeShuffleMatmulMicrokernel,
    #[comptime] reads: MatmulOperands<MatmulRead>,
) {
    match comptime!(microkernel.meet()) {
        CubeMeet::Atomic => meet_atomically::<EA, D>(cube, dest, a, b, microkernel, reads),
        CubeMeet::InSlots => meet_in_slots::<EA, D>(cube, dest, a, b, microkernel, reads),
    }
}

/// The cube's run, its planes adding their partials atomically into one accumulator, which the
/// cube hands to `dest` at `cube` once it has synchronized.
#[cube]
fn meet_atomically<EA: Numeric, D: ServedDestination>(
    cube: &Region,
    dest: &D,
    a: &Tile,
    b: &Tile,
    #[comptime] microkernel: CubeShuffleMatmulMicrokernel,
    #[comptime] reads: MatmulOperands<MatmulRead>,
) {
    let c = dest.tile().at(cube);
    let (a, a_scale) = a.factor();
    let (b, b_scale) = b.factor();
    let mut accumulator = c.smem_accumulation::<EA>();
    let block = comptime!(microkernel.software_matmul());
    let mut sum = open_sum::<EA>(accumulator.sink(), &a, &b, block);
    sum.zero();

    for step in cube {
        plane_shuffle_microkernel(&step, &sum, &a, &b, reads);
    }

    accumulator
        .sink_mut()
        .dequantize_from(&sum.mul(&a_scale).mul(&b_scale));

    sync_cube();

    accumulator.source().consumed_by::<D>(dest, cube);
}

/// The cube's run, each plane landing its partial in a slot of its own, which the output adds
/// in plane order as the cube hands it to `dest` at `cube`.
#[cube]
fn meet_in_slots<EA: Numeric, D: ServedDestination>(
    cube: &Region,
    dest: &D,
    a: &Tile,
    b: &Tile,
    #[comptime] microkernel: CubeShuffleMatmulMicrokernel,
    #[comptime] reads: MatmulOperands<MatmulRead>,
) {
    let c = dest.tile().at(cube);
    let (a, a_scale) = a.factor();
    let (b, b_scale) = b.factor();
    let accumulator =
        c.smem_slots_accumulation::<EA>(comptime!(microkernel.planes_along_k().get()));
    let block = comptime!(microkernel.software_matmul());
    let mut sum = open_sum::<EA>(&c, &a, &b, block);
    sum.zero();

    let steps = cube.walk();

    // A plane's place along the split, which is its slot among the writers.
    let writer = steps.position(comptime!(microkernel.split()));
    for step in steps {
        plane_shuffle_microkernel(&step, &sum, &a, &b, reads);
    }

    accumulator.drain(&sum.mul(&a_scale).mul(&b_scale), writer);
    accumulator.source().consumed_by::<D>(dest, cube);
}

/// The sum `over` opens for `a · b`: the register block `block` names, or the plane's fragments
/// where it names none.
#[cube]
fn open_sum<EA: Numeric>(
    over: &Tile,
    a: &Tile,
    b: &Tile,
    #[comptime] block: Option<SoftwareMatmul>,
) -> Tile {
    match block {
        Some(block) => over.register_accumulator::<EA>(a, b, block, Semiring::SumProd),
        None => over.accumulator::<EA>(a, b, Semiring::SumProd),
    }
}
