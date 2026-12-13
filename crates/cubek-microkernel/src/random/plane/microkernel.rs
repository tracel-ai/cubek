use crate::random::{Distribution, PrngState, Seeds, TranscendentalForm};
use cubecl::tile::{Region, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// The most steps a plane's walk writes out one after another: past it, a loop, which keeps a long
/// run of draws from bloating the kernel.
const MOST_UNROLLED_STEP_COUNT: usize = 8;

/// One plane's run: each draw of `D` off this lane's generator, seeded for its position in the
/// launch, written to the lines of one step of `plane`'s walk, a line of each row of the step,
/// the row's lines one per lane. The steps are written out where the walk holds a known few.
///
/// Assumes what `PlaneRandomMicrokernel::random` assumes.
#[cube]
pub fn plane_random_microkernel<D: Distribution, E: Numeric, N: Size>(
    plane: &Region,
    run: &Tile,
    args: &D::Args,
    seeds: &Seeds,
    #[comptime] form: TranscendentalForm,
) {
    let mut state = PrngState::<N>::seeded(ABSOLUTE_POS, seeds);
    let params = D::params::<E, N>(args);
    let steps = plane.walk();
    let unrolled = unrolls_steps(steps.total());
    #[unroll(unrolled)]
    for step in steps {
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

/// Whether a walk of `count` steps is written out step after step: a count known at expansion, at
/// most [`MOST_UNROLLED_STEP_COUNT`].
#[cube]
fn unrolls_steps(count: usize) -> comptime_type!(bool) {
    intrinsic!(|_| count
        .constant()
        .and_then(|count| count.try_as_usize())
        .is_some_and(|count| count <= MOST_UNROLLED_STEP_COUNT))
}
