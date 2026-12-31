use super::region_bounds::{RegionBoxBounds, build_region_views};
use crate::map::{MapProgram, cast_to_f32, eval_program};
use cubecl::ir::ElemType;
use cubecl::std::tensor::layout::Coords1d;
use cubecl::tile::Tile;
use cubecl::tile::kind::Masked;
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};

/// IEEE 754 `f32` bit pattern of `+Inf`: every non-negative finite magnitude has strictly smaller
/// `u32` bits.
const F32_INF_BITS: u32 = 0x7F80_0000;

/// A cube evaluating a compile-time [`MapProgram`] cell by cell over a drained Region of memory
/// tiles into an output Region window, reading each input view and writing `out` at its own vector
/// width.
///
/// # Assumptions
///
/// - The configured [`MapProgram`] has `input_count` in `1..=MAX_MAP_INPUT_COUNT`, references
///   operand `0` (`in0`), and every active `operand_index` in `1..=3` corresponds to a
///   `ComptimeOption::Some` slot passed to [`map`](Self::map) or
///   [`map_with_amax`](Self::map_with_amax).
/// - `scalar0` is `ComptimeOption::Some` if and only if the configured program reads
///   [`MapOperand::Scalar0`](crate::map::MapOperand::Scalar0).
/// - After applying each view's optional role restriction, every active input view and `out` are
///   memory tiles on the same Subspace, placed at one Region, laid row-major over it, each tile's
///   vector width dividing its innermost extent, with `out` and every input tile holding the
///   facade's element type.
/// - Every unit of the cube calls a task method once in uniform control flow after a cube barrier
///   making all writes into the input tiles visible.
///
/// # Guarantees
///
/// - Evaluates every active step of the program in `f32` and rounds once into `out`'s element.
/// - Writes every cell of the Region inside `out`'s bound and no other, reading each vector of
///   every active input view once.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeRegionMapMicrokernel {
    #[cube(comptime)]
    element: ElemType,
    #[cube(comptime)]
    program: MapProgram,
}

impl CubeRegionMapMicrokernel {
    /// The shared memory, in bytes, its amax reduction takes
    /// ([`map_with_amax`](Self::map_with_amax)): the one `Atomic<u32>` the cube reduces its
    /// largest magnitude into, padding included.
    pub const AMAX_SHARED_BYTES: usize = 16;

    /// Creates a cube region map microkernel writing `element` via `program`.
    pub const fn new(element: ElemType, program: MapProgram) -> Self {
        Self { element, program }
    }

    /// Element type of the input and output region tiles.
    pub const fn element(&self) -> ElemType {
        self.element
    }

    /// Compile-time bytecode evaluated over each element of the region.
    pub const fn program(&self) -> MapProgram {
        self.program
    }
}

#[cube]
impl CubeRegionMapMicrokernel {
    /// Evaluates the configured program over `(in0, in1, in2, in3)` and optional `scalar0`,
    /// writing the result into `out`.
    ///
    /// The Scope Instance is one cube: unit `u` takes chunks `u + i · CUBE_DIM`, each chunk as
    /// wide as the widest active input view or `out`. It issues no barrier.
    pub fn map(
        &self,
        in0: &Tile,
        in1: &ComptimeOption<Tile>,
        in2: &ComptimeOption<Tile>,
        in3: &ComptimeOption<Tile>,
        out: &Tile,
        scalar0: ComptimeOption<f32>,
    ) {
        let define!(E) = comptime!(self.element);
        let size!(V) = out.vector_size();
        cube_region_map_microkernel::<E, V>(
            in0,
            in1,
            in2,
            in3,
            out,
            scalar0,
            comptime!(self.program),
        )
    }

    /// As [`map`](Self::map), also raising `amax[0]` (the bit-pattern of a non-negative `f32`
    /// held in `Atomic<u32>`) to the largest finite magnitude written inside
    /// `[0..bounds.row_count, 0..bounds.col_count)` for a box at
    /// `(bounds.row_origin, bounds.col_origin)`.
    ///
    /// The Scope Instance is one cube: evaluates and writes `out`, then reduces each plane's
    /// largest finite magnitude into one shared `Atomic<u32>` and raises `amax[0]` once from unit
    /// `0`. It issues two cube barriers.
    ///
    /// # Assumptions
    ///
    /// - `bounds.box_col_count > 0` and
    ///   `bounds.box_row_count * bounds.box_col_count == out.space().cells()`, with
    ///   `bounds.box_col_count` equal to `out`'s row width.
    /// - `amax` holds at least one word initialized to the bit-pattern of a non-negative `f32`
    ///   (typically `0` for `0.0f32`).
    /// - `CUBE_DIM` is a multiple of `PLANE_DIM` (no partial planes).
    /// - `out`'s vector width `V` divides `bounds.box_col_count`, `bounds.col_origin`, and
    ///   `bounds.col_count`, so every output vector lies wholly inside or wholly outside
    ///   `[0..bounds.col_count)` and requires no lane-wise column masking.
    /// - The device supports plane operations (`Plane::Ops`), shared `Atomic<u32>` load/store/max,
    ///   and global `Atomic<u32>` max.
    ///
    /// # Guarantees
    ///
    /// - Writes every cell of `out` identically to [`map`](Self::map).
    /// - Atomically raises `amax[0]` to at least the largest finite magnitude written within
    ///   `[0..bounds.row_count, 0..bounds.col_count)`, ignoring `+Inf`, `-Inf`, and `NaN` cells.
    ///
    /// # Panics
    ///
    /// At expansion if `bounds` does not match `out`'s cell count.
    #[allow(clippy::too_many_arguments)]
    pub fn map_with_amax(
        &self,
        in0: &Tile,
        in1: &ComptimeOption<Tile>,
        in2: &ComptimeOption<Tile>,
        in3: &ComptimeOption<Tile>,
        out: &Tile,
        scalar0: ComptimeOption<f32>,
        amax: &[Atomic<u32>],
        bounds: RegionBoxBounds,
    ) {
        let define!(E) = comptime!(self.element);
        let size!(V) = out.vector_size();
        cube_region_map_with_amax_microkernel::<E, V>(
            in0,
            in1,
            in2,
            in3,
            out,
            scalar0,
            amax,
            bounds,
            comptime!(self.program),
        )
    }
}

#[cube]
fn cube_region_map_microkernel<E: Float, V: Size>(
    in0: &Tile,
    in1: &ComptimeOption<Tile>,
    in2: &ComptimeOption<Tile>,
    in3: &ComptimeOption<Tile>,
    out: &Tile,
    scalar0: ComptimeOption<f32>,
    #[comptime] program: MapProgram,
) {
    let views = build_region_views(in0, in1, in2, in3, program);
    let _ = map_box::<E, V>(
        &views,
        out,
        scalar0,
        &ComptimeOption::new_None(),
        program,
        false,
    );
}

#[cube]
fn cube_region_map_with_amax_microkernel<E: Float, V: Size>(
    in0: &Tile,
    in1: &ComptimeOption<Tile>,
    in2: &ComptimeOption<Tile>,
    in3: &ComptimeOption<Tile>,
    out: &Tile,
    scalar0: ComptimeOption<f32>,
    amax: &[Atomic<u32>],
    bounds: RegionBoxBounds,
    #[comptime] program: MapProgram,
) {
    let cube_max = Shared::<[Atomic<u32>]>::new_slice(1usize);
    init_cube_amax(&cube_max);

    comptime!(assert!(
        bounds.box_col_count > 0
            && bounds.box_row_count * bounds.box_col_count == out.space().cells(),
        "RegionBoxBounds ({}x{}) does not match out tile cells ({})",
        bounds.box_row_count,
        bounds.box_col_count,
        out.space().cells()
    ));
    let views = build_region_views(in0, in1, in2, in3, program);
    let full_box = bounds.row_origin + comptime!(bounds.box_row_count) <= bounds.row_count
        && bounds.col_origin + comptime!(bounds.box_col_count) <= bounds.col_count;
    let opt_bounds = ComptimeOption::new_Some(bounds);
    let most = if full_box {
        map_box::<E, V>(&views, out, scalar0, &opt_bounds, program, false)
    } else {
        map_box::<E, V>(&views, out, scalar0, &opt_bounds, program, true)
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
fn view_width_at(
    views: &Sequence<Tile>,
    #[comptime] idx: usize,
    #[comptime] count: usize,
    #[comptime] fallback: usize,
) -> comptime_type!(usize) {
    if idx < count {
        views.index(idx).vector_size()
    } else {
        fallback
    }
}

#[cube]
fn map_box<E: Float, V: Size>(
    views: &Sequence<Tile>,
    out: &Tile,
    scalar0: ComptimeOption<f32>,
    bounds: &ComptimeOption<RegionBoxBounds>,
    #[comptime] program: MapProgram,
    #[comptime] masked: bool,
) -> Vector<E, V> {
    let out_width = V::value();
    let w0 = view_width_at(views, 0usize, program.input_count, out_width);
    let w1 = view_width_at(views, 1usize, program.input_count, out_width);
    let w2 = view_width_at(views, 2usize, program.input_count, out_width);
    let w3 = view_width_at(views, 3usize, program.input_count, out_width);
    if comptime!(w0 == out_width && w1 == out_width && w2 == out_width && w3 == out_width) {
        map_box_matched::<E, V>(views, out, scalar0, bounds, program, masked)
    } else {
        let size!(C) = comptime!(w0.max(w1).max(w2).max(w3).max(out_width));
        map_box_repacked::<E, V, C>(views, out, scalar0, bounds, program, masked)
    }
}

#[cube]
fn map_box_matched<E: Float, V: Size>(
    views: &Sequence<Tile>,
    out: &Tile,
    scalar0: ComptimeOption<f32>,
    bounds: &ComptimeOption<RegionBoxBounds>,
    #[comptime] program: MapProgram,
    #[comptime] masked: bool,
) -> Vector<E, V> {
    let width = V::value();
    let chunks = comptime!(out.space().cells() / width);
    let mut window = out.clone();
    let mut written = window.flat_mut::<E, V>();
    let mut flats = Sequence::<Masked<'_, Vector<E, V>, Coords1d>>::new();
    #[unroll]
    for input_idx in 0..program.input_count {
        flats.push(views.index(input_idx).flat::<E, V>());
    }
    let mut most = Vector::<E, V>::new(E::new(0.0));
    for at in range_stepped(UNIT_POS as usize, chunks, CUBE_DIM as usize) {
        let value = eval_matched::<E, V>(&flats, at, scalar0, program);
        written.write(at, value);
        most = maybe_update_most::<E, V>(most, value, at, bounds, masked);
    }
    most
}

#[cube]
fn eval_matched<E: Float, V: Size>(
    flats: &Sequence<Masked<'_, Vector<E, V>, Coords1d>>,
    at: usize,
    scalar0: ComptimeOption<f32>,
    #[comptime] program: MapProgram,
) -> Vector<E, V> {
    let mut loaded = Sequence::<Vector<f32, V>>::new();
    #[unroll]
    for input_idx in 0..program.input_count {
        loaded.push(cast_to_f32::<E, V>(flats.index(input_idx).read(at)));
    }
    eval_program::<E, V>(&loaded, scalar0, program)
}

#[cube]
fn map_box_repacked<E: Float, V: Size, C: Size>(
    views: &Sequence<Tile>,
    out: &Tile,
    scalar0: ComptimeOption<f32>,
    bounds: &ComptimeOption<RegionBoxBounds>,
    #[comptime] program: MapProgram,
    #[comptime] masked: bool,
) -> Vector<E, V> {
    let mut window = out.clone();
    let mut written = window.flat_mut::<E, V>();
    let (width, chunk) = (V::value(), C::value());
    let (lines, chunks) = comptime!((chunk / width, out.space().cells() / chunk));
    let mut most = Vector::<E, V>::new(E::new(0.0));
    for at in range_stepped(UNIT_POS as usize, chunks, CUBE_DIM as usize) {
        let mut loaded_chunks = Sequence::<Array<f32>>::new();
        #[unroll]
        for input_idx in 0..program.input_count {
            let view = views.index(input_idx);
            let size!(W) = view.vector_size();
            loaded_chunks.push(cells_of_f32::<E, W, C>(view, at));
        }
        #[unroll]
        for line in 0..lines {
            let vec_idx = at * lines + line;
            let value = eval_repacked_line::<E, V>(&loaded_chunks, line, scalar0, program);
            written.write(vec_idx, value);
            most = maybe_update_most::<E, V>(most, value, vec_idx, bounds, masked);
        }
    }
    most
}

#[cube]
fn eval_repacked_line<E: Float, V: Size>(
    loaded_chunks: &Sequence<Array<f32>>,
    #[comptime] line: usize,
    scalar0: ComptimeOption<f32>,
    #[comptime] program: MapProgram,
) -> Vector<E, V> {
    let mut loaded = Sequence::<Vector<f32, V>>::new();
    #[unroll]
    for input_idx in 0..program.input_count {
        loaded.push(vector_at_f32::<V>(loaded_chunks.index(input_idx), line));
    }
    eval_program::<E, V>(&loaded, scalar0, program)
}

/// The `C` cells of chunk `at` of `tile`, read `W` a vector and widened to `f32`.
#[cube]
fn cells_of_f32<E: Float, W: Size, C: Size>(tile: &Tile, at: usize) -> Array<f32> {
    let values = tile.flat::<E, W>();
    let (width, chunk) = (W::value(), C::value());
    let lines = comptime!(chunk / width);
    let mut cells = Array::<f32>::new(chunk);
    #[unroll]
    for line in 0..lines {
        let vector = values.read(at * lines + line);
        #[unroll]
        for cell in 0..width {
            cells[line * width + cell] = f32::cast_from(vector.extract(cell));
        }
    }
    cells
}

/// Line `line` of `cells`, `V` `f32` elements from `line · V` on.
#[cube]
fn vector_at_f32<V: Size>(cells: &Array<f32>, #[comptime] line: usize) -> Vector<f32, V> {
    let width = V::value();
    let first = comptime!(line * width);
    let mut vector = Vector::<f32, V>::empty();
    #[unroll]
    for cell in 0..V::value() {
        vector.insert(cell, cells[first + cell]);
    }
    vector
}

#[cube(harness)]
pub fn finite_abs<E: Float, V: Size>(value: Vector<E, V>) -> Vector<E, V> {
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
fn maybe_update_most<E: Float, V: Size>(
    most: Vector<E, V>,
    value: Vector<E, V>,
    vec_idx: usize,
    bounds: &ComptimeOption<RegionBoxBounds>,
    #[comptime] masked: bool,
) -> Vector<E, V> {
    #[comptime]
    match bounds {
        ComptimeOption::Some(box_bounds) => {
            update_most::<E, V>(most, value, vec_idx, box_bounds, masked)
        }
        ComptimeOption::None => most,
    }
}

#[cube]
fn update_most<E: Float, V: Size>(
    most: Vector<E, V>,
    value: Vector<E, V>,
    vec_idx: usize,
    bounds: &RegionBoxBounds,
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
    bounds: &RegionBoxBounds,
) -> Vector<E, V> {
    let cell = vec_idx * V::value();
    let box_cols = comptime!(bounds.box_col_count);
    let local_row = cell / box_cols;
    let local_col = cell % box_cols;
    if bounds.row_origin + local_row < bounds.row_count
        && bounds.col_origin + local_col < bounds.col_count
    {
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
pub fn raise_global_amax(amax: &[Atomic<u32>], bits: u32) {
    if bits > 0u32 && bits < F32_INF_BITS {
        amax[0usize].fetch_max(bits);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::map::{
        MAX_MAP_INPUT_COUNT, MAX_MAP_STEP_COUNT, MapInputView, MapOperand, MapStep, MapStepOp,
    };
    use cubecl::TestRuntime;
    use cubecl::ir::FloatKind;

    fn identity_program() -> MapProgram {
        let mut inputs = [MapInputView::UNUSED; MAX_MAP_INPUT_COUNT];
        inputs[0] = MapInputView {
            operand_index: 0,
            restricted_dim: None,
        };
        let mut steps = [MapStep::UNUSED; MAX_MAP_STEP_COUNT];
        steps[0] = MapStep {
            op: MapStepOp::Identity,
            lhs: MapOperand::Input(0),
            rhs: MapOperand::Unused,
        };
        MapProgram {
            input_count: 1,
            inputs,
            step_count: 1,
            steps,
            output_step_index: 0,
            has_scalar_input: false,
        }
    }

    #[test]
    fn facade_exposes_configured_element_and_program() {
        let elem = ElemType::Float(FloatKind::F16);
        let program = identity_program();
        let mk = CubeRegionMapMicrokernel::new(elem, program);
        assert_eq!(mk.element(), elem);
        assert_eq!(mk.program(), program);
        assert_eq!(CubeRegionMapMicrokernel::AMAX_SHARED_BYTES, 16);
    }

    #[test]
    fn finite_abs_zeroes_infinities_and_nan() {
        let values = [-3.5f32, f32::INFINITY, f32::NEG_INFINITY, f32::NAN];
        let out = finite_abs::harness::<TestRuntime, f32, Const<4>>(&values);
        assert_eq!(out[0], 3.5f32);
        assert_eq!(out[1], 0.0f32);
        assert_eq!(out[2], 0.0f32);
        assert_eq!(out[3], 0.0f32);
    }
}
