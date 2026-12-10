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

    /// As [`swiglu`](Self::swiglu), also raising `amax[0]` (the bit-pattern of a non-negative
    /// `f32` held in `Atomic<u32>`) to the largest magnitude written inside `[0..rows, 0..cols)`
    /// for a box whose origin is `(row_origin, col_origin)`.
    ///
    /// # Assumptions
    ///
    /// - Those of `cube_region_swiglu_microkernel`.
    /// - `amax` holds at least one word, initialized to the bit-pattern of a non-negative `f32`
    ///   (typically `0` for `0.0f32`).
    /// - `out`'s vector width divides both `out`'s innermost extent and `cols`.
    #[allow(clippy::too_many_arguments)]
    pub fn swiglu_with_amax(
        &self,
        gate: &Tile,
        up: &Tile,
        out: &Tile,
        amax: &[Atomic<u32>],
        row_origin: usize,
        col_origin: usize,
        rows: usize,
        cols: usize,
    ) {
        let define!(E) = comptime!(self.element);
        let size!(G) = gate.vector_size();
        let size!(U) = up.vector_size();
        let size!(V) = out.vector_size();
        cube_region_swiglu_with_amax_microkernel::<E, G, U, V>(
            gate, up, out, amax, row_origin, col_origin, rows, cols,
        )
    }
}

/// As [`cube_region_swiglu_microkernel`], additionally reducing the largest magnitude of all
/// in-bound cells written by the cube into `amax[0]` via plane reduction and `Atomic::fetch_max`.
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn cube_region_swiglu_with_amax_microkernel<E: Float, G: Size, U: Size, V: Size>(
    gate: &Tile,
    up: &Tile,
    out: &Tile,
    amax: &[Atomic<u32>],
    row_origin: usize,
    col_origin: usize,
    rows: usize,
    cols: usize,
) {
    let (gate_width, up_width, width) = (G::value(), U::value(), V::value());
    let chunk = comptime!(gate_width.max(up_width).max(width));
    let lines = comptime!(chunk / width);
    let chunks = comptime!(out.space().cells() / chunk);
    let box_rows = comptime!(out.space().extent_at(out.space().rank() - 2));
    let box_cols = comptime!(out.space().extent_at(out.space().rank() - 1));
    let full_box = row_origin + box_rows <= rows && col_origin + box_cols <= cols;
    let cube_max = Shared::<[Atomic<u32>]>::new_slice(1usize);
    if UNIT_POS == 0 {
        cube_max[0usize].store(0u32);
    }
    let mut window = out.clone();
    let mut written = window.flat_mut::<E, V>();
    let mut most = Vector::<E, V>::new(E::new(0.0));

    if full_box {
        for at in range_stepped(UNIT_POS as usize, chunks, CUBE_DIM as usize) {
            let g = cells_of::<E, G>(gate, at, chunk);
            let u = cells_of::<E, U>(up, at, chunk);
            #[unroll]
            for line in 0..lines {
                let first = comptime!(line * width);
                let vec_idx = at * lines + line;
                let value =
                    gated::<E, V>(vector_at::<E, V>(&g, first), vector_at::<E, V>(&u, first));
                written.write(vec_idx, value);
                most = max(most, Vector::abs(value));
            }
        }
    } else {
        for at in range_stepped(UNIT_POS as usize, chunks, CUBE_DIM as usize) {
            let g = cells_of::<E, G>(gate, at, chunk);
            let u = cells_of::<E, U>(up, at, chunk);
            #[unroll]
            for line in 0..lines {
                let first = comptime!(line * width);
                let vec_idx = at * lines + line;
                let value =
                    gated::<E, V>(vector_at::<E, V>(&g, first), vector_at::<E, V>(&u, first));
                written.write(vec_idx, value);
                let cell = vec_idx * width;
                let local_row = cell / box_cols;
                let local_col = cell % box_cols;
                if row_origin + local_row < rows && col_origin + local_col < cols {
                    most = max(most, Vector::abs(value));
                }
            }
        }
    }

    let mut one = most.extract(0usize);
    #[unroll]
    for i in 1..V::value() {
        one = max(one, most.extract(i));
    }
    let plane_most = f32::cast_from(plane_max(one));
    sync_cube();
    if UNIT_POS_PLANE == 0 {
        cube_max[0usize].fetch_max(u32::reinterpret(plane_most));
    }
    sync_cube();
    if UNIT_POS == 0 {
        let bits = cube_max[0usize].load();
        if bits > 0u32 {
            amax[0usize].fetch_max(bits);
        }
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
