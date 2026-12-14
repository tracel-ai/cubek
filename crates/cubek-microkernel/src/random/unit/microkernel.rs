use crate::random::{Distribution, PrngState, Seeds, TranscendentalForm};
use cubecl::tile::Tile;
use cubecl::{self as cubecl, cube, prelude::*};

/// One unit's run: every line of `out`, the unit's window of the output, drawn from `D` in turn
/// off a generator seeded for the unit's position in the launch. A last draw that reaches past
/// the window writes only its lines inside it.
///
/// Assumes what `UnitRandomMicrokernel::random` assumes.
#[cube]
pub fn unit_random_microkernel<D: Distribution, E: Numeric, N: Size>(
    out: &mut Tile,
    args: &D::Args,
    seeds: &Seeds,
    #[comptime] form: TranscendentalForm,
) {
    let mut state = PrngState::<N>::seeded(ABSOLUTE_POS, seeds);
    let params = D::params::<E, N>(args);
    let lines_per_draw = D::LINES_PER_DRAW;
    let line_count = out.flat::<E, N>().shape();
    let draws = line_count.div_ceil(lines_per_draw);
    let mut lines = out.flat_mut::<E, N>();
    for nth in 0..draws {
        let drawn = D::draw::<E, N>(&params, &mut state, form);
        #[unroll]
        for k in 0..lines_per_draw {
            let line = nth * lines_per_draw + k;
            if line < line_count {
                lines.write(line, *drawn.index(k));
            }
        }
    }
}
