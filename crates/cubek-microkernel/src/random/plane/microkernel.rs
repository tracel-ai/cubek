use crate::random::{Distribution, PrngState, Seeds, TranscendentalForm};
use cubecl::tile::{Region, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// One plane's run: each draw of `D` off this lane's generator, seeded for its position in the
/// launch, written to the lines of one step of `plane`'s walk, a line of each row of the step,
/// the row's lines one per lane.
#[cube]
pub fn plane_random_microkernel<D: Distribution, E: Numeric, N: Size>(
    plane: &Region,
    run: &Tile,
    args: &D,
    seeds: &Seeds,
    #[comptime] form: TranscendentalForm,
) {
    let mut state = PrngState::<N>::seeded(ABSOLUTE_POS, seeds);
    let params = D::params::<E, N>(args);
    for step in plane {
        let drawn = D::draw::<E, N>(&params, &mut state, form);
        let rows = step.walk();
        #[unroll]
        for nth in 0..D::LINES_PER_DRAW {
            let value = *drawn.index(nth);
            for line in rows.region(nth) {
                let mut tile = run.at(&line);
                tile.flat_mut::<E, N>().write(0, value);
            }
        }
    }
}
