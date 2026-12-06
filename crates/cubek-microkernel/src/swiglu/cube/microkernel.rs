use super::base::CubeSwigluMicrokernel;
use crate::row_store::{CubeStage, CubeStore};
use crate::swiglu::gated::gated;
use cubecl::tile::{Region, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// One cube's runs, a group of `microkernel.units` units each: `out = silu(gate) ⊙ up`, each unit
/// of a group its lines of the group's run. `input` is windowed to the cube's box, both halves of
/// it: the gate's run, then the up's; `out` is the cube's window of the output, which its groups
/// write through one store, straight or staged and encoded as `stage` says.
///
/// A unit's lines are `unit + i · units`; where the units do not divide the run, a unit's last
/// one lies past it and is neither read nor written. The input lays `halves_apart` lines of the
/// gate before the next of the up: the whole run where the row is one pair.
#[cube]
pub fn cube_swiglu_microkernel<E: Float, N: Size>(
    cube: &Region,
    input: &Tile,
    out: &Tile,
    #[comptime] microkernel: CubeSwigluMicrokernel,
    #[comptime] stage: CubeStage,
) {
    let mut store = CubeStore::new::<E, N>(out.clone(), stage);
    let (units, run_lines, apart) = comptime!((
        microkernel.units,
        microkernel.run_lines,
        microkernel.halves_apart,
    ));
    let unrolled = microkernel.unrolled();

    for group in cube {
        // A group's units lie along `x` and the cube's groups along `y`, as its resources state
        // them.
        let (slot, unit) = (UNIT_POS_Y as usize, UNIT_POS_X as usize);

        let run_in = input.at(&group);
        let halves = run_in.flat::<E, N>();
        let mut run_out = store.owner(&group, slot * run_lines);

        #[unroll(unrolled)]
        for i in 0..microkernel.lines_per_unit() {
            let line = unit + i * units;
            if run_lines.is_multiple_of(units) || line < run_lines {
                let mut at = line;
                if comptime!(apart != run_lines) {
                    at = (line / apart) * comptime!(2 * apart) + line % apart;
                }
                let (gate, up) = (halves.read(at), halves.read(at + apart));
                run_out.write::<E, N>(line, gated::<E, N>(gate, up));
            }
        }
    }

    store.finish();
}
