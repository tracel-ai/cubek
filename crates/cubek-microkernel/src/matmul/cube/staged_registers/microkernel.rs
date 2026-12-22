use super::resolved::CubeStagedRegistersWalk;
use crate::matmul::MatmulMicrokernel;
use crate::matmul::unit::UnitRegistersMatmulMicrokernel;
use cubecl::tile::launch::{ServedDestination, ServedDestinationExpand};
use cubecl::tile::procedural::Procedural;
use cubecl::tile::{Region, Semiring, StageStorage, Stages, Tile, Walk};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_std::layout::BindingOrder;

/// `dest = a · b` over the box `cube`, along `run`: the cube's units fill the stages together, each
/// sums its cells out of every one, and drains them once the run ends.
///
/// # Assumptions
///
/// - Every unit of the cube calls it with the same `run`, `cube` and `storage`.
/// - A cube barrier comes between its last read of shared memory and the next write into it.
/// - The walk's room counts each slot at no fewer bytes than its stages declare.
///
/// # Guarantees
///
/// - `dest` receives the box at `cube` once, every unit of the cube taking part.
#[cube]
pub fn cube_staged_registers_microkernel<EA: Numeric, D: ServedDestination>(
    run: Walk,
    a: &Tile,
    b: &Tile,
    dest: &D,
    cube: &Region,
    #[comptime] walk: CubeStagedRegistersWalk,
    #[comptime] storage: StageStorage,
) {
    let (a, a_scale) = a.factor();
    let (b, b_scale) = b.factor();
    let sum = open_sum::<EA>(&dest.tile().at(cube), &a, &b, walk.cell);

    let mut stages = Stages::smem_in(
        &run,
        &a,
        &b,
        storage,
        walk.pipelining,
        walk.room,
        walk.decoded,
    );
    stages.walk(run, |slot, stage| {
        slot.consume(|a_stage, b_stage| {
            contract_stage(stage, &sum, a_stage, b_stage, walk.cell);
        });
    });
    stages.free();

    sum.mul(&a_scale).mul(&b_scale).consumed_by::<D>(dest, cube);
}

/// A zeroed register sum over the box of `over`, one value a cell of `cell`.
#[cube]
fn open_sum<EA: Numeric>(
    over: &Tile,
    a: &Tile,
    b: &Tile,
    #[comptime] cell: UnitRegistersMatmulMicrokernel,
) -> Tile {
    let staged = as_staged(b, cell);
    let mut sum = over.register_accumulator::<EA>(
        a,
        &staged,
        comptime!(UnitRegistersMatmulMicrokernel::register_budget()),
        Semiring::SumProd,
    );
    sum.zero();
    sum
}

/// A stand-in for the stages of `b`, in lines as `cell` contracts them: along `K`, those `b` is
/// bound in; along `N`, one value, however many its buffer is read at once.
#[cube]
fn as_staged(b: &Tile, #[comptime] cell: UnitRegistersMatmulMicrokernel) -> Tile {
    match comptime!(cell.statement().orders.rhs) {
        BindingOrder::InBufferOrder => b.clone(),
        BindingOrder::Stated => {
            let space = b.space();
            Procedural::zero::<f32>(space).tile::<f32>()
        }
    }
}

/// `sum += a · b` over one stage: each step of `K`, each unit runs `cell` on every cell of its
/// block, unrolled so that the cells of a row and of a column share what they read.
#[cube]
fn contract_stage(
    stage: &Region,
    sum: &Tile,
    a: &Tile,
    b: &Tile,
    #[comptime] cell: UnitRegistersMatmulMicrokernel,
) {
    for plane in stage {
        for step in plane {
            for cells in step.walk().unrolled() {
                for unit in cells {
                    cell.runtime().matmul(&unit, sum, a, b);
                }
            }
        }
    }
}
