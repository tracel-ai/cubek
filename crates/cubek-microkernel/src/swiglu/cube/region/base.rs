use super::microkernel::{
    cube_region_swiglu_microkernel, cube_region_swiglu_with_amax_microkernel,
};
use cubecl::ir::ElemType;
use cubecl::tile::Tile;
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};

/// A cube gating a Region of a product its planes drained into memory: the gate's and the up's
/// values of the Region as two tiles, and the Region's window of the output, `silu(gate) ⊙ up` cell
/// by cell, each tile read or written at its own width.
///
/// # Assumptions
///
/// - `gate`, `up` and `out` are memory tiles on the same Subspace, placed at one Region, laid
///   row-major over it, each tile's width dividing its innermost extent, `out` of the facade's
///   element.
/// - Every unit of the cube calls a task method once, in uniform control flow, after a cube
///   barrier that made every write into `gate` and `up` visible.
///
/// # Guarantees
///
/// - It writes every cell of the Region inside the output's bound and no other, and reads each
///   vector of `gate` and `up` once.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeRegionSwigluMicrokernel {
    #[cube(comptime)]
    element: ElemType,
}

/// Origin and bounds of a cube's SwiGLU output box inside the full `[rows, cols]` half: the box,
/// `box_rows` by `box_cols`, at `(row_origin, col_origin)`.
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
    /// The cube gating into an output of `element`.
    pub fn new(element: ElemType) -> Self {
        Self { element }
    }
}

#[cube]
impl CubeRegionSwigluMicrokernel {
    /// `out`, the Region's window of the output, set to `silu(gate) ⊙ up` at each of its cells.
    ///
    /// The Scope Instance is one cube: unit `u` takes the Region's chunks `u + i · units`, each
    /// chunk as wide as the widest of the three tiles, reading `gate` and `up` and writing `out`.
    /// It issues no barrier.
    pub fn swiglu(&self, gate: &Tile, up: &Tile, out: &Tile) {
        let define!(E) = comptime!(self.element);
        let size!(G) = gate.vector_size();
        let size!(U) = up.vector_size();
        let size!(V) = out.vector_size();
        cube_region_swiglu_microkernel::<E, G, U, V>(gate, up, out)
    }

    /// As [`swiglu`](CubeRegionSwigluMicrokernel::swiglu), also raising `amax[0]` (the bit-pattern
    /// of a non-negative `f32` held in `Atomic<u32>`) to the largest magnitude written inside
    /// `[0..bounds.rows, 0..bounds.cols)` for a box at `(bounds.row_origin, bounds.col_origin)`.
    ///
    /// The Scope Instance is one cube: as [`swiglu`](CubeRegionSwigluMicrokernel::swiglu), then
    /// each plane's largest magnitude meets in one shared `Atomic<u32>` and the cube's first unit
    /// raises `amax[0]` once. It issues two cube barriers.
    ///
    /// # Assumptions
    ///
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
    /// - Atomically raises `amax[0]` to at least the largest magnitude written within
    ///   `[0..bounds.rows, 0..bounds.cols)`, an infinite one included. The atomics compare the
    ///   bits of non-negative `f32`s, which order as the values do, a NaN's above every number: a
    ///   NaN written raises `amax[0]` to a NaN where the device's plane maximum keeps it, and is
    ///   left out where its plane maximum drops NaNs (IEEE `maxNum`).
    ///
    /// # Panics
    ///
    /// As the kernel expands, where `bounds` does not match `out`'s cells.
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
