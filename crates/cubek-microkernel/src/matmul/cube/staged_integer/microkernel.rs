use super::block::{CodesUnderScales, IntegerUnitSums};
use super::resolved::CubeStagedIntegerWalk;
use crate::matmul::unit::UnitRegistersMatmulMicrokernel;
use cubecl::tile::launch::{ServedDestination, ServedDestinationExpand};
use cubecl::tile::procedural::Procedural;
use cubecl::tile::{Dimension, Region, Semiring, StageStorage, Stages, Tile, Walk};
use cubecl::{self as cubecl, cube, prelude::*};

/// `dest = a · b` over the box `cube`, along `run`, `a` and `b` whole words of 8-bit codes under
/// their block scales: the cube's units fill the stages together with both as they are stored, each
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
pub fn cube_staged_integer_microkernel<EA: Numeric, D: ServedDestination>(
    run: Walk,
    a: &Tile,
    b: &Tile,
    dest: &D,
    cube: &Region,
    #[comptime] walk: CubeStagedIntegerWalk,
    #[comptime] storage: StageStorage,
) {
    let (a, a_scale) = a.factor();
    let (b, b_scale) = b.factor();

    let mut sums = IntegerUnitSums::zeroed(walk.block);
    let mut stages = Stages::smem_in(
        &run,
        &a.scales_kept_beside(),
        &b.scales_kept_beside(),
        storage,
        walk.pipelining,
        walk.room,
        None,
    );
    stages.walk(run, |slot, stage| {
        slot.consume(|a_stage, b_stage| {
            let a_codes = CodesUnderScales::of(a_stage);
            let b_codes = CodesUnderScales::of(b_stage);
            for plane in stage {
                for step in plane {
                    sums.add_products(&step, &a_codes, &b_codes);
                }
            }
        });
    });
    stages.free();

    let sum = open_accumulator::<EA>(&dest.tile().at(cube), &a, &b);
    for plane in cube.planes() {
        let cells = plane.walk().region(0usize).walk();
        place_sums(cells, &sum, &sums, walk.output);
    }
    sum.mul(&a_scale).mul(&b_scale).consumed_by::<D>(dest, cube);
}

/// The accumulator of the box `over` a destination takes, one value a cell, opened as for a product
/// of floats lying as `a` and `b` do.
#[cube]
fn open_accumulator<EA: Numeric>(over: &Tile, a: &Tile, b: &Tile) -> Tile {
    over.register_accumulator::<EA>(
        &one_value_a_line(a),
        &one_value_a_line(b),
        comptime!(UnitRegistersMatmulMicrokernel::register_budget()),
        Semiring::SumProd,
    )
}

/// A float tile over the box of `operand`.
#[cube]
fn one_value_a_line(operand: &Tile) -> Tile {
    let space = operand.space();
    Procedural::zero::<f32>(space).tile::<f32>()
}

/// Every cell of `sums` in its place of `sum`, `cells` the walk of a unit's block, whose rows and
/// columns lie along `output`.
#[cube]
fn place_sums(cells: Walk, sum: &Tile, sums: &IntegerUnitSums, #[comptime] output: [Dimension; 2]) {
    let [rows, columns] = comptime!(output);
    for cell in cells.unrolled() {
        let value = sums.cell(cell.coord(rows), cell.coord(columns));
        for unit in &cell {
            let mut held = sum.at(&unit);
            held.init::<f32>(value);
        }
    }
}
