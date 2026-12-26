use cubecl::tile::{Dimension, Region, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

use crate::map::{MapGenerator, PrngState};

/// Draws a contiguous run of `out` for one unit from a coordinate-seeded [`PrngState`].
///
/// The PRNG stream index is derived solely from `unit.origin(dim) / N` (never `ABSOLUTE_POS`),
/// guaranteeing deterministic, launch-geometry-independent streams.
#[cube]
pub fn unit_generate_microkernel<E: Numeric, N: Size>(
    unit: &Region,
    out: &mut Tile,
    #[comptime] dim: Dimension,
    param0: f32,
    param1: f32,
    seed0: u32,
    seed1: u32,
    seed2: u32,
    seed3: u32,
    #[comptime] generator: MapGenerator,
) {
    let stream_line = unit.origin(dim) / N::value();
    let mut state = PrngState::<N>::seeded(stream_line, seed0, seed1, seed2, seed3);
    let params = PrngState::<N>::prepare_params::<E>(param0, param1, generator);
    let lines_per_draw = comptime!(generator.lines_per_draw_count());
    let line_count = out.flat::<E, N>().shape();
    let draws = line_count.div_ceil(lines_per_draw);
    let mut lines = out.flat_mut::<E, N>();
    for nth in 0..draws {
        let drawn = state.draw::<E>(&params, generator);
        #[unroll]
        for k in 0..lines_per_draw {
            let line = nth * lines_per_draw + k;
            if line < line_count {
                lines.write(line, *drawn.index(k));
            }
        }
    }
}
