use crate::swiglu::gated::gated;
use cubecl::ir::ElemType;
use cubecl::tile::Tile;
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};

/// A cube gating a Region of a product its planes drained into memory: the gate's and the up's
/// values of the Region as two tiles, and the Region's window of the output, `silu(gate) ⊙ up` cell
/// by cell. The cube's units deal the output's vectors among them and meet nowhere.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeRegionSwigluMicrokernel {
    #[cube(comptime)]
    units: usize,
    #[cube(comptime)]
    element: ElemType,
}

impl CubeRegionSwigluMicrokernel {
    /// The cube's `units` units gating into an output of `element`.
    pub fn new(units: usize, element: ElemType) -> Self {
        Self { units, element }
    }
}

#[cube]
impl CubeRegionSwigluMicrokernel {
    /// `out`, the Region's window of the output, set to `silu(gate) ⊙ up` at each of its cells, at
    /// the output's own width (`cube_region_swiglu_microkernel`).
    ///
    /// # Assumptions
    ///
    /// Those of `cube_region_swiglu_microkernel`.
    pub fn swiglu(&self, gate: &Tile, up: &Tile, out: &Tile) {
        let define!(E) = comptime!(self.element);
        let size!(V) = out.vector_size();
        cube_region_swiglu_microkernel::<E, V>(gate, up, out, comptime!(self.units))
    }
}

/// The cube's `units` units writing `out[m, j] = E(silu(f32(gate[m, j])) · f32(up[m, j]))` over the
/// Region `out` is the window of, `V` cells a write: unit `u` takes the output's vectors
/// `u + i · units`, reading the vector's cells of `gate` and `up` one at a time, since a box
/// drained into memory is laid one element a line. A vector past the Region is neither read nor
/// written, and the output masks those past its bound.
///
/// # Assumptions
///
/// - `gate`, `up` and `out` are memory tiles on the same Subspace, placed at one Region, laid
///   row-major over it, `V` dividing its innermost extent.
/// - `units` is the cube's unit count, read from the Partitioning, and every unit of the cube calls
///   it once, in uniform control flow.
/// - Every write into `gate` and `up` is visible to every unit of the cube: its caller has met a
///   cube barrier since they were written.
///
/// # Guarantees
///
/// It writes every cell of the Region inside the output's bound and no other, reads each cell of
/// `gate` and `up` once, and issues no barrier.
#[cube]
pub fn cube_region_swiglu_microkernel<E: Float, V: Size>(
    gate: &Tile,
    up: &Tile,
    out: &Tile,
    #[comptime] units: usize,
) {
    let width = V::value();
    let lines = comptime!(out.space().cells() / width);
    let unit = UNIT_POS as usize;
    let gates = gate.flat::<E, Const<1>>();
    let ups = up.flat::<E, Const<1>>();
    let mut window = out.clone();
    let mut written = window.flat_mut::<E, V>();

    for i in 0..comptime!(lines.div_ceil(units)) {
        let line = unit + i * units;
        if lines.is_multiple_of(units) || line < lines {
            let first = line * width;
            let mut g = Vector::<E, V>::empty();
            let mut u = Vector::<E, V>::empty();
            #[unroll]
            for element in 0..width {
                g.insert(element, gates.read(first + element).extract(0usize));
                u.insert(element, ups.read(first + element).extract(0usize));
            }
            written.write(line, gated::<E, V>(g, u));
        }
    }
}
