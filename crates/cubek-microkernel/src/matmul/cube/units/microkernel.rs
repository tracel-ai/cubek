use crate::matmul::unit::UnitRegistersMatmulMicrokernel;
use cubecl::tile::launch::{ServedDestination, ServedDestinationExpand};
use cubecl::tile::stage::Pipelining;
use cubecl::tile::{Dimension, Region, Semiring, SoftwareMatmul, StageStorage, Stages, Tile, Walk};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_std::UNIT_REGISTERS;

/// The most partials a unit keeps, half its registers and one more: past that too few are left to
/// read its operands in.
const MAX_PARTIAL_COUNT: usize = UNIT_REGISTERS as usize / 2 + 1;

/// One cube's box of the output, `c = a · b` over `run`, its run of the contraction: the cube
/// stages both operands in shared memory a step of `run` at a time, and every unit contracts its
/// own block out of each stage in its registers.
///
/// # Assumptions
///
/// - Every unit of the cube calls it with the same `run`, `cube` and `storage`.
/// - `block` is the block the partitioning of `cube` hands each unit.
///
/// # Guarantees
///
/// - `dest` receives the cube's box at `cube` once, every unit writing its own block.
#[cube]
pub fn cube_units_microkernel<EA: Numeric, D: ServedDestination>(
    run: Walk,
    a: &Tile,
    b: &Tile,
    dest: &D,
    cube: &Region,
    #[comptime] block: UnitRegistersMatmulMicrokernel,
    #[comptime] staggered: Option<Dimension>,
    #[comptime] storage: StageStorage,
) {
    let sum = dest.tile().at(cube).register_accumulator::<EA>(
        a,
        b,
        comptime!(software_matmul(&block)),
        Semiring::SumProd,
    );
    let mut stages = Stages::smem(&run, a, b, storage, Pipelining::SINGLE, None);

    stages.walk(run, |slot, stage| {
        let sum_stage = sum.at(stage);
        slot.consume(|a_stage, b_stage| {
            contract_stage(stage, &sum_stage, a_stage, b_stage, block, staggered);
        });
    });
    stages.free();

    sum.consumed_by::<D>(dest, cube);
}

/// How a unit sums `block`: one partial a lane of a line of `K` while those leave it registers to
/// read its operands in, the lanes added every step past that.
fn software_matmul(block: &UnitRegistersMatmulMicrokernel) -> SoftwareMatmul {
    let held = block.block();
    let partials = held.rows.get() * held.columns.get() * held.depth.get();
    match partials <= MAX_PARTIAL_COUNT {
        true => block.drained_software_matmul(),
        false => block.software_matmul(),
    }
}

/// Every unit's block of `stage`, contracted into `sum` out of `a` and `b`, the stage's operands.
///
/// Units apart along `staggered` start at different steps: at the same one, where the stage lays
/// the steps inside the rows, each reads its own row on the same bank of shared memory.
#[cube]
fn contract_stage(
    stage: &Region,
    sum: &Tile,
    a: &Tile,
    b: &Tile,
    #[comptime] block: UnitRegistersMatmulMicrokernel,
    #[comptime] staggered: Option<Dimension>,
) {
    for plane in stage {
        let (sum_plane, a_plane, b_plane) = (sum.at(&plane), a.at(&plane), b.at(&plane));
        for unit in &plane {
            let (sum_unit, a_unit, b_unit) =
                (sum_plane.at(&unit), a_plane.at(&unit), b_plane.at(&unit));
            let steps = unit.walk();
            let total = steps.total();
            let first = match staggered {
                Some(dimension) => unit.coord(dimension) % total,
                None => 0,
            };
            for i in 0..total {
                let step = steps.region(wrapped(first + i, total));
                block.runtime().matmul(&step, &sum_unit, &a_unit, &b_unit);
            }
        }
    }
}

/// `index`, below twice `count`, wrapped around `count`.
#[cube(harness)]
fn wrapped(index: usize, count: usize) -> usize {
    select(index >= count, index - count, index)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::TestRuntime;

    /// The last index keeps, the count itself starts over.
    #[test]
    fn an_index_past_the_count_starts_over() {
        assert_eq!(wrapped::harness::<TestRuntime>(6, 7), 6);
        assert_eq!(wrapped::harness::<TestRuntime>(7, 7), 0);
        assert_eq!(wrapped::harness::<TestRuntime>(12, 7), 5);
    }
}
