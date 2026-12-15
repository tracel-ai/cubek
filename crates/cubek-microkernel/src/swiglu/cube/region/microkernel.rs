use super::SwigluBoxBounds;
use crate::swiglu::gated::gated;
use cubecl::tile::Tile;
use cubecl::{self as cubecl, cube, prelude::*};

/// As `cube_region_swiglu_microkernel`, additionally reducing the largest magnitude of all
/// in-bound cells written by the cube into `amax[0]` via plane reduction, a cube-local
/// `Shared<[Atomic<u32>]>`, and one global `Atomic::fetch_max` per cube.
///
/// Its Assumptions and Guarantees are
/// [`CubeRegionSwigluMicrokernel::swiglu_with_amax`](super::CubeRegionSwigluMicrokernel::swiglu_with_amax)'s.
#[cube]
pub fn cube_region_swiglu_with_amax_microkernel<E: Float, G: Size, U: Size, V: Size>(
    gate: &Tile,
    up: &Tile,
    out: &Tile,
    amax: &[Atomic<u32>],
    bounds: &SwigluBoxBounds,
) {
    let cube_max = Shared::<[Atomic<u32>]>::new_slice(1usize);
    init_cube_amax(&cube_max);

    comptime!(assert!(
        bounds.box_cols > 0 && bounds.box_rows * bounds.box_cols == out.space().cells(),
        "SwigluBoxBounds ({}x{}) does not match out tile cells ({})",
        bounds.box_rows,
        bounds.box_cols,
        out.space().cells()
    ));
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
    if comptime!(gate_width == width && up_width == width) {
        gate_box_matched::<E, V>(gate, up, out, bounds, masked)
    } else {
        gate_box_repacked::<E, G, U, V>(gate, up, out, bounds, masked)
    }
}

#[cube]
fn gate_box_matched<E: Float, V: Size>(
    gate: &Tile,
    up: &Tile,
    out: &Tile,
    bounds: &SwigluBoxBounds,
    #[comptime] masked: bool,
) -> Vector<E, V> {
    let width = V::value();
    let chunks = comptime!(out.space().cells() / width);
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
    bounds: &SwigluBoxBounds,
    #[comptime] masked: bool,
) -> Vector<E, V> {
    let mut window = out.clone();
    let mut written = window.flat_mut::<E, V>();
    let (gate_width, up_width, width) = (G::value(), U::value(), V::value());
    let size!(C) = comptime!(gate_width.max(up_width).max(width));
    let chunk = C::value();
    let (lines, chunks) = comptime!((chunk / width, out.space().cells() / chunk));
    let mut most = Vector::<E, V>::new(E::new(0.0));
    for at in range_stepped(UNIT_POS as usize, chunks, CUBE_DIM as usize) {
        let g = cells_of::<E, G, C>(gate, at);
        let u = cells_of::<E, U, C>(up, at);
        #[unroll]
        for line in 0..lines {
            let vec_idx = at * lines + line;
            let value = gated::<E, V>(vector_at::<E, V>(&g, line), vector_at::<E, V>(&u, line));
            written.write(vec_idx, value);
            most = update_most::<E, V>(most, value, vec_idx, bounds, masked);
        }
    }
    most
}

/// IEEE 754 `f32` bit pattern of `+Inf`: every non-negative finite magnitude has strictly smaller
/// `u32` bits.
const F32_INF_BITS: u32 = 0x7F80_0000;

#[cube]
fn finite_abs<E: Float, V: Size>(value: Vector<E, V>) -> Vector<E, V> {
    let abs = Vector::abs(value);
    let mut out = Vector::<E, V>::empty();
    #[unroll]
    for i in 0..V::value() {
        let elem = abs.extract(i);
        let bits = u32::reinterpret(f32::cast_from(elem));
        out.insert(i, select(bits < F32_INF_BITS, elem, E::new(0.0)));
    }
    out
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
        max(most, finite_abs::<E, V>(value))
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
        max(most, finite_abs::<E, V>(value))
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
    if bits > 0u32 && bits < F32_INF_BITS {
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
    if bits > 0u32 && bits < F32_INF_BITS {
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
pub fn cube_region_swiglu_microkernel<E: Float, G: Size, U: Size, V: Size>(
    gate: &Tile,
    up: &Tile,
    out: &Tile,
) {
    // A width is read outside `comptime!`, where it expands to the size the kernel defined.
    let (gate_width, up_width, width) = (G::value(), U::value(), V::value());
    if comptime!(gate_width == width && up_width == width) {
        swiglu_matched::<E, V>(gate, up, out);
    } else {
        swiglu_repacked::<E, G, U, V>(gate, up, out);
    }
}

#[cube]
fn swiglu_matched<E: Float, V: Size>(gate: &Tile, up: &Tile, out: &Tile) {
    let width = V::value();
    let chunks = comptime!(out.space().cells() / width);
    let mut window = out.clone();
    let mut written = window.flat_mut::<E, V>();
    let gate_vals = gate.flat::<E, V>();
    let up_vals = up.flat::<E, V>();
    for at in range_stepped(UNIT_POS as usize, chunks, CUBE_DIM as usize) {
        written.write(at, gated::<E, V>(gate_vals.read(at), up_vals.read(at)));
    }
}

#[cube]
fn swiglu_repacked<E: Float, G: Size, U: Size, V: Size>(gate: &Tile, up: &Tile, out: &Tile) {
    let mut window = out.clone();
    let mut written = window.flat_mut::<E, V>();
    let (gate_width, up_width, width) = (G::value(), U::value(), V::value());
    let size!(C) = comptime!(gate_width.max(up_width).max(width));
    let chunk = C::value();
    let (lines, chunks) = comptime!((chunk / width, out.space().cells() / chunk));
    for at in range_stepped(UNIT_POS as usize, chunks, CUBE_DIM as usize) {
        let g = cells_of::<E, G, C>(gate, at);
        let u = cells_of::<E, U, C>(up, at);
        #[unroll]
        for line in 0..lines {
            written.write(
                at * lines + line,
                gated::<E, V>(vector_at::<E, V>(&g, line), vector_at::<E, V>(&u, line)),
            );
        }
    }
}

/// The `C` cells of chunk `at` of `tile`, read `W` a vector, one cell an entry.
#[cube]
fn cells_of<E: Float, W: Size, C: Size>(tile: &Tile, at: usize) -> Array<E> {
    let values = tile.flat::<E, W>();
    let (width, chunk) = (W::value(), C::value());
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

/// Line `line` of `cells`, `V` of them from `line · V` on.
#[cube]
fn vector_at<E: Float, V: Size>(cells: &Array<E>, #[comptime] line: usize) -> Vector<E, V> {
    let width = V::value();
    let first = comptime!(line * width);
    let mut vector = Vector::<E, V>::empty();
    #[unroll]
    for cell in 0..V::value() {
        vector.insert(cell, cells[first + cell]);
    }
    vector
}
