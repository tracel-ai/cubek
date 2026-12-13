use super::bound::BoundScalar;
use super::layout::Nvfp4OutputLayout;
use super::microkernel::cube_region_nvfp4_swiglu_microkernel;
use crate::swiglu::cube::SwigluBoxBounds;
use cubecl::ir::ElemType;
use cubecl::tile::Tile;
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};

/// A cube gating a Region of a product drained into shared memory (`silu(gate) ⊙ up`) and
/// quantizing the result directly to packed NVFP4 (`e2m1` nibbles + `ue4m3` block scales) in
/// registers, without writing an intermediate float tensor to global memory.
///
/// # Assumptions
///
/// - The device converts to `e2m1` and `ue4m3` and runs plane shuffles, as
///   [`swiglu_nvfp4`](Self::swiglu_nvfp4) states with its other Assumptions.
///
/// # Guarantees
///
/// - Its task method's: every in-bound 64-element group of the Region is encoded once, its
///   values saturated to the format's range.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeRegionNvfp4SwigluMicrokernel {
    #[cube(comptime)]
    element: ElemType,
}

impl CubeRegionNvfp4SwigluMicrokernel {
    /// Gating and NVFP4-quantizing a shared-memory Region holding `element`.
    pub fn new(element: ElemType) -> Self {
        Self { element }
    }
}

#[cube]
impl CubeRegionNvfp4SwigluMicrokernel {
    /// Gate `gate` and `up` over the cube's `[bounds.box_rows, bounds.box_cols]` Region at
    /// `(bounds.row_origin, bounds.col_origin)` and write packed NVFP4 words and packed `ue4m3`
    /// block-scale words directly to global memory.
    ///
    /// The Scope Instance is one cube: each 8-lane group of a plane takes a 64-element group of a
    /// row a turn, its lanes meeting through plane shuffles, and every lane writes its word of
    /// `out_words`, the group's first its word of `out_scales`. It issues no cube barrier and does
    /// not read `CUBE_POS`.
    ///
    /// # Assumptions
    ///
    /// - `gate` and `up` are dense, unswizzled shared-memory tiles on the same Subspace holding
    ///   finite float values, with `bounds.box_rows * bounds.box_cols == gate.space().cells()`,
    ///   `bounds.box_cols % 64 == 0`, `bounds.cols % 64 == 0`, `bounds.col_origin % 64 == 0`, and
    ///   positive power-of-two vector widths.
    /// - Every unit of the cube calls this once in uniform control flow after a cube barrier
    ///   making all writes to `gate` and `up` visible.
    /// - `PLANE_DIM` is a positive multiple of 8 and `CUBE_DIM` is a positive multiple of
    ///   `PLANE_DIM`.
    /// - The device supports plane shuffle instructions (`Plane::Ops`) and `e2m1x2`/`e4m3`
    ///   conversions.
    /// - `out_words` and `out_scales` are sized for `layout` over `[0..bounds.rows, 0..bounds.cols)`,
    ///   every computed linear index fits in `u32`, and `bound`, `out_words`, and `out_scales` do
    ///   not alias.
    ///
    /// # Guarantees
    ///
    /// - Writes every in-bound cell inside `[0..bounds.rows, 0..bounds.cols)` to `out_words` and
    ///   `out_scales` relative to the per-tensor scale `bound` gives.
    /// - Where `bound` is below the largest magnitude the cube computes, a block whose scale would
    ///   pass the largest `ue4m3` (448) takes 448, and its values clamp at 6 of it, the largest
    ///   `e2m1`: the block saturates, finite, never infinite or NaN.
    ///
    /// # Panics
    ///
    /// At expansion if `gate` and `up` span different spaces, `bounds` does not match `gate`'s
    /// cell count with `box_cols` a positive multiple of 64, or either vector width is not a
    /// power of two.
    #[allow(clippy::too_many_arguments)]
    pub fn swiglu_nvfp4(
        &self,
        gate: &Tile,
        up: &Tile,
        bounds: SwigluBoxBounds,
        bound: &BoundScalar,
        layout: &Nvfp4OutputLayout,
        out_words: &mut Box<[u32]>,
        out_scales: &mut Box<[u32]>,
    ) {
        let define!(E) = comptime!(self.element);
        let size!(G) = gate.vector_size();
        let size!(U) = up.vector_size();
        cube_region_nvfp4_swiglu_microkernel::<E, G, U>(
            gate, up, &bounds, bound, layout, out_words, out_scales,
        )
    }
}
