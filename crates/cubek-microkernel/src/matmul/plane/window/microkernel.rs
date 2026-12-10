use cubecl::tile::launch::{ServedDestination, ServedDestinationExpand};
use cubecl::tile::{Region, Semiring, SoftwareMatmul, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// Each unit of `plane` contracting `a · b` over its block and streaming the finished block into
/// `dest`, whatever the cell held: the leaf walks every contracted axis itself, the way a block
/// whose operand a register accumulator cannot step (a gathered one) is contracted.
#[cube]
pub fn plane_window_microkernel<D: ServedDestination>(
    plane: Region,
    a: &Tile,
    b: &Tile,
    dest: &D,
    #[comptime] block: SoftwareMatmul,
) {
    let out = dest.tile();
    let direct = dest.writes_directly();
    for unit in plane {
        if comptime!(direct) {
            let mut accumulator = out.at(&unit).accumulating(block, Semiring::SumProd);
            accumulator.mm(&a.at(&unit), &b.at(&unit));
        } else {
            let local = out.at(&unit).local_box();
            let mut accumulator = local.accumulating(block, Semiring::SumProd);
            accumulator.mm(&a.at(&unit), &b.at(&unit));
            local.consumed_by::<D>(dest, &unit);
        }
    }
}
