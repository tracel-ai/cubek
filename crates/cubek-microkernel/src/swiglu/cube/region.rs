use crate::swiglu::gated::gated;
use cubecl::ir::ElemType;
use cubecl::tile::Tile;
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};

/// A cube gating a Region of a product its planes drained into memory: the gate's and the up's
/// values of the Region as two tiles, and the Region's window of the output, `silu(gate) ⊙ up` cell
/// by cell. The cube's units deal the Region's cells among them and meet nowhere.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeRegionSwigluMicrokernel {
    #[cube(comptime)]
    element: ElemType,
}

impl CubeRegionSwigluMicrokernel {
    /// The cube gating into an output of `element`.
    pub fn new(element: ElemType) -> Self {
        Self { element }
    }
}

#[cube]
impl CubeRegionSwigluMicrokernel {
    /// `out`, the Region's window of the output, set to `silu(gate) ⊙ up` at each of its cells,
    /// each of the three tiles read or written at its own width (`cube_region_swiglu_microkernel`).
    ///
    /// # Assumptions
    ///
    /// Those of `cube_region_swiglu_microkernel`.
    pub fn swiglu(&self, gate: &Tile, up: &Tile, out: &Tile) {
        let define!(E) = comptime!(self.element);
        let size!(G) = gate.vector_size();
        let size!(U) = up.vector_size();
        let size!(V) = out.vector_size();
        cube_region_swiglu_microkernel::<E, G, U, V>(gate, up, out)
    }
}

/// The cube's units writing `out[m, j] = E(silu(f32(gate[m, j])) · f32(up[m, j]))` over the
/// Region `out` is the window of, `gate` read `G` cells a vector, `up` `U` and `out` written `V`.
/// The cells are dealt in chunks of the widest of the three, so each vector of `gate` and `up` is
/// read once: unit `u` takes the chunks `u + i · units`, `units` the cube's (`CUBE_DIM`). A chunk
/// past the Region is neither read nor written, and the output masks the cells past its bound.
///
/// # Assumptions
///
/// - `gate`, `up` and `out` are memory tiles on the same Subspace, placed at one Region, laid
///   row-major over it, `G`, `U` and `V` each dividing its innermost extent.
/// - Every unit of the cube calls it once, in uniform control flow.
/// - Every write into `gate` and `up` is visible to every unit of the cube: its caller has met a
///   cube barrier since they were written.
///
/// # Guarantees
///
/// It writes every cell of the Region inside the output's bound and no other, reads each vector
/// of `gate` and `up` once, and issues no barrier.
#[cube]
pub(crate) fn cube_region_swiglu_microkernel<E: Float, G: Size, U: Size, V: Size>(
    gate: &Tile,
    up: &Tile,
    out: &Tile,
) {
    // A width is read outside `comptime!`, where it expands to the size the kernel defined.
    let (gate_width, up_width, width) = (G::value(), U::value(), V::value());
    let chunk = comptime!(gate_width.max(up_width).max(width));
    let lines = comptime!(chunk / width);
    let chunks = comptime!(out.space().cells() / chunk);
    let mut window = out.clone();
    let mut written = window.flat_mut::<E, V>();

    for at in range_stepped(UNIT_POS as usize, chunks, CUBE_DIM as usize) {
        let g = cells_of::<E, G>(gate, at, chunk);
        let u = cells_of::<E, U>(up, at, chunk);
        #[unroll]
        for line in 0..lines {
            let first = comptime!(line * width);
            written.write(
                at * lines + line,
                gated::<E, V>(vector_at::<E, V>(&g, first), vector_at::<E, V>(&u, first)),
            );
        }
    }
}

/// The `chunk` cells of chunk `at` of `tile`, read `W` a vector, one cell an entry.
#[cube]
fn cells_of<E: Float, W: Size>(tile: &Tile, at: usize, #[comptime] chunk: usize) -> Array<E> {
    let values = tile.flat::<E, W>();
    let width = W::value();
    let lines = comptime!(chunk / width);
    let mut cells = Array::<E>::new(chunk);
    #[unroll]
    for line in 0..lines {
        let vector = values.read(at * lines + line);
        #[unroll]
        for cell in 0..width {
            cells[line * width + cell] = vector.extract(cell);
        }
    }
    cells
}

/// The vector of `cells` from `first` on, `V` of them.
#[cube]
fn vector_at<E: Float, V: Size>(cells: &Array<E>, #[comptime] first: usize) -> Vector<E, V> {
    let mut vector = Vector::<E, V>::empty();
    #[unroll]
    for cell in 0..V::value() {
        vector.insert(cell, cells[first + cell]);
    }
    vector
}
