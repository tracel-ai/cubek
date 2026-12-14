use crate::swiglu::gated::gated;
use cubecl::ir::ElemType;
use cubecl::tile::Tile;
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};

/// A cube gating a Region of a product its planes drained into memory: the gate's and the up's
/// values of the Region as two tiles, and the Region's window of the output, `silu(gate) ⊙ up` cell
/// by cell. Plain [`swiglu`](Self::swiglu) issues no barrier; [`swiglu_with_amax`](Self::swiglu_with_amax)
/// additionally reduces the cube's maximum magnitude into a shared `Atomic<u32>` before publishing
/// once per cube.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeRegionSwigluMicrokernel {
    #[cube(comptime)]
    element: ElemType,
}

/// Origin and bounds of a cube's SwiGLU output box inside the full `[rows, cols]` half.
#[derive(CubeType, Clone, Copy)]
pub struct SwigluBoxBounds {
    pub row_origin: usize,
    pub col_origin: usize,
    pub rows: usize,
    pub cols: usize,
    #[cube(comptime)]
    pub box_rows: usize,
    #[cube(comptime)]
    pub box_cols: usize,
}

impl CubeRegionSwigluMicrokernel {
    /// The shared memory, in bytes, its amax reduction takes
    /// ([`swiglu_with_amax`](Self::swiglu_with_amax)): the one `Atomic<u32>` the cube reduces its
    /// largest magnitude into, padding included.
    pub const AMAX_SHARED_BYTES: usize = 16;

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

    /// As [`swiglu`](CubeRegionSwigluMicrokernel::swiglu), also raising `amax[0]` (the bit-pattern
    /// of a non-negative `f32` held in `Atomic<u32>`) to the largest finite magnitude written
    /// inside `[0..bounds.rows, 0..bounds.cols)` for a box at `(bounds.row_origin,
    /// bounds.col_origin)`.
    ///
    /// # Assumptions
    ///
    /// - `gate`, `up`, and `out` satisfy the tiling and element preconditions of
    ///   [`swiglu`](CubeRegionSwigluMicrokernel::swiglu).
    /// - `bounds.box_cols > 0` and `bounds.box_rows * bounds.box_cols == out.space().cells()`,
    ///   with `bounds.box_cols` equal to `out`'s row width.
    /// - `amax` holds at least one word, initialized to the bit-pattern of a non-negative `f32`
    ///   (typically `0` for `0.0f32`).
    /// - `CUBE_DIM` is a multiple of `PLANE_DIM` (no partial planes).
    /// - `out`'s vector width divides `bounds.box_cols`, `bounds.col_origin`, and `bounds.cols`.
    /// - The device supports plane operations (`Plane::Ops`), shared `Atomic<u32>` load/store/max,
    ///   and global `Atomic<u32>` max.
    ///
    /// # Guarantees
    ///
    /// - Writes every cell of `out` identically to [`swiglu`](CubeRegionSwigluMicrokernel::swiglu).
    /// - Atomically raises `amax[0]` to at least the largest finite magnitude written within
    ///   `[0..bounds.rows, 0..bounds.cols)`; NaN handling follows the backend's `max` / `plane_max`
    ///   semantics (NaNs are ignored by IEEE `maxNum` backends).
    /// - Issues two cube barriers (`sync_cube`) for the cube-local shared-memory reduction.
    pub fn swiglu_with_amax(
        &self,
        gate: &Tile,
        up: &Tile,
        out: &Tile,
        amax: &[Atomic<u32>],
        bounds: SwigluBoxBounds,
    ) {
        let define!(E) = comptime!(self.element);
        let size!(G) = gate.vector_size();
        let size!(U) = up.vector_size();
        let size!(V) = out.vector_size();
        comptime!(assert!(
            bounds.box_cols > 0 && bounds.box_rows * bounds.box_cols == out.space().cells(),
            "SwigluBoxBounds ({}x{}) does not match out tile cells ({})",
            bounds.box_rows,
            bounds.box_cols,
            out.space().cells()
        ));
        cube_region_swiglu_with_amax_microkernel::<E, G, U, V>(gate, up, out, amax, &bounds)
    }
}

/// As `cube_region_swiglu_microkernel`, additionally reducing the largest magnitude of all
/// in-bound cells written by the cube into `amax[0]` via plane reduction, a cube-local
/// `Shared<[Atomic<u32>]>`, and one global `Atomic::fetch_max` per cube.
///
/// # Assumptions
///
/// See [`CubeRegionSwigluMicrokernel::swiglu_with_amax`].
///
/// # Guarantees
///
/// See [`CubeRegionSwigluMicrokernel::swiglu_with_amax`].
#[cube]
fn cube_region_swiglu_with_amax_microkernel<E: Float, G: Size, U: Size, V: Size>(
    gate: &Tile,
    up: &Tile,
    out: &Tile,
    amax: &[Atomic<u32>],
    bounds: &SwigluBoxBounds,
) {
    let cube_max = Shared::<[Atomic<u32>]>::new_slice(1usize);
    init_cube_amax(&cube_max);

    let full_box = bounds.row_origin + comptime!(bounds.box_rows) <= bounds.rows
        && bounds.col_origin + comptime!(bounds.box_cols) <= bounds.cols;
    let most = if full_box {
        gate_box::<E, G, U, V>(gate, up, out, bounds, false)
    } else {
        gate_box::<E, G, U, V>(gate, up, out, bounds, true)
    };

    publish_cube_amax::<E, V>(most, &cube_max, amax);
}

#[cube]
fn init_cube_amax(cube_max: &Shared<[Atomic<u32>]>) {
    if UNIT_POS == 0 {
        cube_max[0usize].store(0u32);
    }
}

#[cube]
fn gate_box<E: Float, G: Size, U: Size, V: Size>(
    gate: &Tile,
    up: &Tile,
    out: &Tile,
    bounds: &SwigluBoxBounds,
    #[comptime] masked: bool,
) -> Vector<E, V> {
    let (gate_width, up_width, width) = (G::value(), U::value(), V::value());
    let chunk = comptime!(gate_width.max(up_width).max(width));
    let lines = comptime!(chunk / width);
    let chunks = comptime!(out.space().cells() / chunk);
    if comptime!(gate_width == width && up_width == width) {
        gate_box_matched::<E, V>(gate, up, out, chunks, bounds, masked)
    } else {
        gate_box_repacked::<E, G, U, V>(gate, up, out, chunks, chunk, lines, bounds, masked)
    }
}

#[cube]
fn gate_box_matched<E: Float, V: Size>(
    gate: &Tile,
    up: &Tile,
    out: &Tile,
    #[comptime] chunks: usize,
    bounds: &SwigluBoxBounds,
    #[comptime] masked: bool,
) -> Vector<E, V> {
    let mut window = out.clone();
    let mut written = window.flat_mut::<E, V>();
    let gate_vals = gate.flat::<E, V>();
    let up_vals = up.flat::<E, V>();
    let mut most = Vector::<E, V>::new(E::new(0.0));
    for at in range_stepped(UNIT_POS as usize, chunks, CUBE_DIM as usize) {
        let value = gated::<E, V>(gate_vals.read(at), up_vals.read(at));
        written.write(at, value);
        most = update_most::<E, V>(most, value, at, bounds, masked);
    }
    most
}

#[cube]
fn gate_box_repacked<E: Float, G: Size, U: Size, V: Size>(
    gate: &Tile,
    up: &Tile,
    out: &Tile,
    #[comptime] chunks: usize,
    #[comptime] chunk: usize,
    #[comptime] lines: usize,
    bounds: &SwigluBoxBounds,
    #[comptime] masked: bool,
) -> Vector<E, V> {
    let mut window = out.clone();
    let mut written = window.flat_mut::<E, V>();
    let width = V::value();
    let mut most = Vector::<E, V>::new(E::new(0.0));
    for at in range_stepped(UNIT_POS as usize, chunks, CUBE_DIM as usize) {
        let g = cells_of::<E, G>(gate, at, chunk);
        let u = cells_of::<E, U>(up, at, chunk);
        #[unroll]
        for line in 0..lines {
            let first = comptime!(line * width);
            let vec_idx = at * lines + line;
            let value = gated::<E, V>(vector_at::<E, V>(&g, first), vector_at::<E, V>(&u, first));
            written.write(vec_idx, value);
            most = update_most::<E, V>(most, value, vec_idx, bounds, masked);
        }
    }
    most
}

#[cube]
fn update_most<E: Float, V: Size>(
    most: Vector<E, V>,
    value: Vector<E, V>,
    vec_idx: usize,
    bounds: &SwigluBoxBounds,
    #[comptime] masked: bool,
) -> Vector<E, V> {
    if masked {
        update_most_masked::<E, V>(most, value, vec_idx, bounds)
    } else {
        max(most, Vector::abs(value))
    }
}

#[cube]
fn update_most_masked<E: Float, V: Size>(
    most: Vector<E, V>,
    value: Vector<E, V>,
    vec_idx: usize,
    bounds: &SwigluBoxBounds,
) -> Vector<E, V> {
    let cell = vec_idx * V::value();
    let box_cols = comptime!(bounds.box_cols);
    let local_row = cell / box_cols;
    let local_col = cell % box_cols;
    if bounds.row_origin + local_row < bounds.rows && bounds.col_origin + local_col < bounds.cols {
        max(most, Vector::abs(value))
    } else {
        most
    }
}

#[cube]
fn publish_cube_amax<E: Float, V: Size>(
    most: Vector<E, V>,
    cube_max: &Shared<[Atomic<u32>]>,
    amax: &[Atomic<u32>],
) {
    let mut one = most.extract(0usize);
    #[unroll]
    for i in 1..V::value() {
        one = max(one, most.extract(i));
    }
    let plane_most = plane_max(f32::cast_from(one));
    sync_cube();
    merge_plane_amax(plane_most, cube_max);
    sync_cube();
    flush_cube_amax(cube_max, amax);
}

#[cube]
fn merge_plane_amax(plane_most: f32, cube_max: &Shared<[Atomic<u32>]>) {
    if UNIT_POS_PLANE == 0 {
        raise_shared_amax(cube_max, u32::reinterpret(plane_most));
    }
}

#[cube]
fn raise_shared_amax(cube_max: &Shared<[Atomic<u32>]>, bits: u32) {
    if bits > 0u32 {
        cube_max[0usize].fetch_max(bits);
    }
}

#[cube]
fn flush_cube_amax(cube_max: &Shared<[Atomic<u32>]>, amax: &[Atomic<u32>]) {
    if UNIT_POS == 0 {
        raise_global_amax(amax, cube_max[0usize].load());
    }
}

#[cube]
fn raise_global_amax(amax: &[Atomic<u32>], bits: u32) {
    if bits > 0u32 {
        amax[0usize].fetch_max(bits);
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

    if comptime!(gate_width == width && up_width == width) {
        swiglu_matched::<E, V>(gate, up, out, chunks);
    } else {
        swiglu_repacked::<E, G, U, V>(gate, up, out, chunks, chunk, lines);
    }
}

#[cube]
fn swiglu_matched<E: Float, V: Size>(
    gate: &Tile,
    up: &Tile,
    out: &Tile,
    #[comptime] chunks: usize,
) {
    let mut window = out.clone();
    let mut written = window.flat_mut::<E, V>();
    let gate_vals = gate.flat::<E, V>();
    let up_vals = up.flat::<E, V>();
    for at in range_stepped(UNIT_POS as usize, chunks, CUBE_DIM as usize) {
        written.write(at, gated::<E, V>(gate_vals.read(at), up_vals.read(at)));
    }
}

#[cube]
fn swiglu_repacked<E: Float, G: Size, U: Size, V: Size>(
    gate: &Tile,
    up: &Tile,
    out: &Tile,
    #[comptime] chunks: usize,
    #[comptime] chunk: usize,
    #[comptime] lines: usize,
) {
    let mut window = out.clone();
    let mut written = window.flat_mut::<E, V>();
    let width = V::value();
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
