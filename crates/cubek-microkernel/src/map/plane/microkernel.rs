use cubecl::tile::{Dimension, Region, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

use crate::map::{MapGenerator, PrngState};

/// Maximum number of plane walk steps unrolled inline; longer walks loop to avoid code bloat.
const MOST_UNROLLED_STEP_COUNT: usize = 8;

/// Coalesced plane-scope pseudorandom draw: every lane advances its own coordinate-seeded
/// [`PrngState`] and writes adjacent lines side-by-side per step, unrolling when the step count is
/// known at compile time and at most [`MOST_UNROLLED_STEP_COUNT`].
#[cube]
pub fn plane_generate_microkernel<E: Numeric, N: Size>(
    plane: &Region,
    run: &Tile,
    #[comptime] dim: Dimension,
    param0: f32,
    param1: f32,
    seed0: u32,
    seed1: u32,
    seed2: u32,
    seed3: u32,
    #[comptime] generator: MapGenerator,
) {
    let stream_line = (plane.origin(dim) / N::value()) + (UNIT_POS_X as usize);
    let mut state = PrngState::<N>::seeded(stream_line, seed0, seed1, seed2, seed3);
    let params = PrngState::<N>::prepare_params::<E>(param0, param1, generator);
    let lines_per_draw = comptime!(generator.lines_per_draw_count());
    let steps = plane.walk();
    let unrolled = unrolls_steps(steps.total());
    #[unroll(unrolled)]
    for step in steps {
        let drawn = state.draw::<E>(&params, generator);
        let rows = step.walk();
        #[unroll]
        for nth in 0..lines_per_draw {
            let value = *drawn.index(nth);
            for line in rows.region(nth) {
                let mut tile = run.at(&line);
                tile.flat_mut::<E, N>().write(0, value);
            }
        }
    }
}

#[cube]
fn unrolls_steps(count: usize) -> comptime_type!(bool) {
    intrinsic!(|_| count
        .constant()
        .and_then(|count| count.try_as_usize())
        .is_some_and(|count| count <= MOST_UNROLLED_STEP_COUNT))
}
