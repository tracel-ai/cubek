use cubecl::prelude::*;
use cubecl::tile::{Monoid, Region, Tile};
use cubecl::{self as cubecl, cube};

/// One block of the cube's walk: this plane's rows, then this unit's columns and channel lines,
/// each output cell combining its window's taps of `input` under `monoid`. Masked reads past the
/// input's edge return `monoid`'s identity element.
///
/// Assumes what [`CubeWindowReduceMicrokernel::window_reduce`](super::CubeWindowReduceMicrokernel::window_reduce)
/// assumes.
#[cube]
pub fn cube_window_reduce_microkernel(
    block: &Region,
    output: &Tile,
    input: &Tile,
    #[comptime] monoid: Monoid,
) {
    for plane in block {
        let output = output.at(&plane);
        let input = input.at(&plane);
        for cell in plane {
            let mut reduced = output.at(&cell);
            reduced.reduce_dimension(&input.at(&cell), monoid);
        }
    }
}
