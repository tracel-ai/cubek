use cubecl::tile::{Region, Semiring, SoftwareMatmul, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// Each unit of `plane` writing `out = a · b (+ past · b) (+ wrapped · b)` over its block as a
/// memory window, whatever the cell held: the leaf walks every contracted axis itself, the way a
/// block whose operand a register accumulator cannot step (a gathered one) is contracted. `past`
/// and `wrapped` are more reads of the same contraction, each reading zero wherever `a` reads, so
/// a caller splits one operand across buffers without this kernel knowing which.
#[cube]
pub fn plane_window_microkernel(
    plane: Region,
    a: &Tile,
    past: ComptimeOption<Tile>,
    wrapped: ComptimeOption<Tile>,
    b: &Tile,
    out: &Tile,
    #[comptime] block: SoftwareMatmul,
) {
    for unit in plane {
        let b = b.at(&unit);
        let mut accumulator = out.at(&unit).accumulating(block, Semiring::SumProd);
        accumulator.mm(&a.at(&unit), &b);
        #[comptime]
        match &past {
            ComptimeOption::Some(past) => accumulator.mma(&past.at(&unit), &b),
            ComptimeOption::None => {}
        }
        #[comptime]
        match &wrapped {
            ComptimeOption::Some(wrapped) => accumulator.mma(&wrapped.at(&unit), &b),
            ComptimeOption::None => {}
        }
    }
}
