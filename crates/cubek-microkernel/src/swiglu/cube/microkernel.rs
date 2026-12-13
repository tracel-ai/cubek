use crate::row_store::{CubeStage, CubeStore, RunShare, run_holds_line};
use crate::swiglu::H;
use crate::swiglu::gated::gated;
use cubecl::tile::{Region, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// One cube's runs, a group of units each laid out as `share` says: `out = silu(gate) ⊙ up`, each
/// unit of a group its lines of the group's run, the gate and the up read as the run's two
/// Restrictions along [`H`]. A share past
/// [`MAX_UNROLLED_LINES`](RunShare::MAX_UNROLLED_LINES) lines a unit is walked in a loop.
///
/// A unit's lines are `unit + i · units`; where the units do not divide the run, a unit's last
/// one lies past it and is neither read nor written.
#[cube]
pub fn cube_swiglu_microkernel<E: Float, N: Size>(
    cube: &Region,
    input: &Tile,
    out: &Tile,
    #[comptime] share: RunShare,
    #[comptime] stage: CubeStage,
) {
    let mut store = CubeStore::new::<E, N>(out.clone(), stage);
    let width = N::value();
    let (run_lines, per_unit) =
        comptime!((share.lines_at_width(width), share.per_unit_at_width(width)));
    let unrolled = comptime!(share.unrolled_at_width(width));

    for group in cube {
        // A group's units lie along `x` and the cube's groups along `y`, as its resources state
        // them.
        let (slot, unit) = (UNIT_POS_Y as usize, UNIT_POS_X as usize);

        let run_in = input.at(&group);
        let (gate, up) = (run_in.restricted(H, 0usize), run_in.restricted(H, 1usize));
        let (gates, ups) = (gate.flat::<E, N>(), up.flat::<E, N>());
        let mut run_out = store.owner(&group, slot * run_lines);

        #[unroll(unrolled)]
        for i in 0..per_unit {
            let line = unit + i * share.units;
            if run_holds_line::<N>(line, share) {
                let value = gated::<E, N>(gates.read(line), ups.read(line));
                run_out.write::<E, N>(line, value);
            }
        }
    }

    store.finish();
}
