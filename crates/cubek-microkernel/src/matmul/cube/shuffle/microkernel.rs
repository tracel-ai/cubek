use super::base::CubeMeet;
use crate::matmul::plane::plane_shuffle_microkernel;
use crate::matmul::{MatmulOperands, MatmulRead};
use cubecl::tile::launch::{ServedDestination, ServedDestinationExpand};
use cubecl::tile::stage::Pipelining;
use cubecl::tile::{Dimension, Region, Semiring, SoftwareMatmul, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// One cube's run of the output: `c = a · b` over `cube`, its planes each summing their slice of
/// every step in `EA`, adding their partials into one accumulator in shared memory as `meet` says,
/// and the total handed to `dest` at `cube` once the cube has synchronized, so a half-precision
/// cell rounds once. What `factor` takes out of the operands, nothing for operands decoded as they are read,
/// is applied as each plane adds its partial.
///
/// Two levels under the cube: its `planes` planes, each walking its run of the steps along
/// `split`, then their units. Each plane's drain merges its units' partials across the plane,
/// then adds into the accumulator. The units read each operand as `reads` says.
#[cube]
pub fn cube_shuffle_microkernel<EA: Numeric, D: ServedDestination>(
    cube: &Region,
    dest: &D,
    a: &Tile,
    b: &Tile,
    #[comptime] block: Option<SoftwareMatmul>,
    #[comptime] meet: CubeMeet,
    #[comptime] split: Dimension,
    #[comptime] planes: usize,
    #[comptime] reads: MatmulOperands<MatmulRead>,
) {
    let c = dest.tile().at(cube);
    let (a, a_scale) = a.factor();
    let (b, b_scale) = b.factor();

    match meet {
        CubeMeet::Atomic => {
            let mut accumulator = c.smem_accumulation::<EA>();
            let mut sum = open_sum::<EA>(accumulator.sink(), &a, &b, block);
            sum.zero();

            for step in cube {
                plane_shuffle_microkernel(&step, &sum, &a, &b, reads, Pipelining::SINGLE);
            }

            accumulator
                .sink_mut()
                .dequantize_from(&sum.mul(&a_scale).mul(&b_scale));

            sync_cube();

            accumulator.source().consumed_by::<D>(dest, cube);
        }
        CubeMeet::InSlots => {
            let accumulator = c.smem_slots_accumulation::<EA>(planes);
            let mut sum = open_sum::<EA>(&c, &a, &b, block);
            sum.zero();

            let steps = cube.walk();

            // A plane's place along the split, which is its slot among the writers.
            let writer = steps.position(split);
            for step in steps {
                plane_shuffle_microkernel(&step, &sum, &a, &b, reads, Pipelining::SINGLE);
            }

            accumulator.drain(&sum.mul(&a_scale).mul(&b_scale), writer);
            accumulator.source().consumed_by::<D>(dest, cube);
        }
    }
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
