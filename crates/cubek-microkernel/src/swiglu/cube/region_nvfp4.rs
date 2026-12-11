use crate::swiglu::cube::SwigluBoxBounds;
use cubecl::ir::ElemType;
use cubecl::quant::scheme::ScaleDtype;
use cubecl::std::quant::round::round_up_to_dtype;
use cubecl::tile::Tile;
use cubecl::{self as cubecl, CubeLaunch, CubeType, IntoRuntime, cube, e2m1x2, e4m3, prelude::*};
use half::{bf16, f16};

/// The one-element calibration bound driving the per-tensor NVFP4 scale, at its own float element.
#[derive(CubeType, CubeLaunch, Clone)]
#[expand(derive(Clone))]
pub enum BoundScalar {
    F32(Box<[f32]>),
    F16(Box<[f16]>),
    Bf16(Box<[bf16]>),
}

/// The per-tensor NVFP4 scale derived from `largest` under `e2m1` span (`12.0`) and `ue4m3` max
/// representable scale (`448.0`), floored at `f32::MIN_POSITIVE`.
#[cube]
fn nvfp4_scale_of_largest_floored<F: Float>(largest: F) -> f32 {
    let unfloored = f32::cast_from(largest * F::new(2.0) / F::new(12.0)) / 448.0f32;
    max(unfloored, f32::MIN_POSITIVE)
}

#[cube]
impl BoundScalar {
    /// The floored NVFP4 per-tensor scale derived from this bound's single element, rounded
    /// through `F` (the activation's float element).
    pub fn nvfp4_coarse_scale<F: Float>(&self) -> f32 {
        let bound_f32 = match self {
            BoundScalar::F32(arr) => arr[0usize],
            BoundScalar::F16(arr) => f32::cast_from(arr[0usize]),
            BoundScalar::Bf16(arr) => f32::cast_from(arr[0usize]),
        };
        nvfp4_scale_of_largest_floored::<F>(F::cast_from(bound_f32))
    }
}

/// Row-major packed NVFP4 layout strides.
#[derive(CubeType, CubeLaunch, Clone)]
#[expand(derive(Clone))]
pub struct RowsNvfp4Layout {
    pub row_words: u32,
    pub row_scale_words: u32,
}

#[cube]
impl RowsNvfp4Layout {
    pub fn indices(&self, r: u32, k_start: u32, lane_in_group: u32) -> (u32, u32) {
        let word_idx = r * self.row_words + (k_start / 8u32) + lane_in_group;
        let scale_idx = r * self.row_scale_words + (k_start / 64u32);
        (word_idx, scale_idx)
    }
}

/// Row-by-row tile-order `(tile_k, tile_rows)` packed NVFP4 layout descriptor with optional strip
/// stagger.
#[derive(CubeType, CubeLaunch, Clone)]
#[expand(derive(Clone))]
pub struct TileOrderNvfp4Layout {
    #[cube(comptime)]
    pub tile_k: usize,
    #[cube(comptime)]
    pub tile_rows: usize,
    pub strip_words: u32,
    pub strip_scale_words: u32,
}

#[cube]
impl TileOrderNvfp4Layout {
    pub fn indices(&self, r: u32, k_start: u32, lane_in_group: u32) -> (u32, u32) {
        let tile_k_u32 = comptime!(self.tile_k as u32);
        let tile_rows_u32 = comptime!(self.tile_rows as u32);
        let words_per_tile_row = comptime!((self.tile_k / 8) as u32);
        let tile_words = comptime!((self.tile_rows * (self.tile_k / 8)) as u32);
        let scale_words_per_tile_row = comptime!((self.tile_k / 64) as u32);
        let tile_scale_words = comptime!((self.tile_rows * (self.tile_k / 64)) as u32);
        let strip = r / tile_rows_u32;
        let r_in = r % tile_rows_u32;
        let k_tile = k_start / tile_k_u32;
        let k_group = (k_start % tile_k_u32) / 64u32;
        let word_idx = strip * self.strip_words
            + k_tile * tile_words
            + r_in * words_per_tile_row
            + k_group * 8u32
            + lane_in_group;
        let scale_idx = strip * self.strip_scale_words
            + k_tile * tile_scale_words
            + r_in * scale_words_per_tile_row
            + k_group;
        (word_idx, scale_idx)
    }
}

/// How packed NVFP4 words and block-scale words are laid out in global memory.
#[derive(CubeType, CubeLaunch, Clone)]
#[expand(derive(Clone))]
pub enum Nvfp4OutputLayout {
    /// Row-major packed `u32` words and `u32` block-scale words (each holding 4 `ue4m3` bytes).
    /// Handles any row count, including ragged decode and prefill shapes.
    Rows(RowsNvfp4Layout),
    /// Row-by-row tile order `(tile_k, tile_rows)` with optional strip stagger.
    TileOrder(TileOrderNvfp4Layout),
}

#[cube]
impl Nvfp4OutputLayout {
    /// Linear `u32` indices `(word_idx, scale_idx)` into `out_words` and `out_scales` for row `r`,
    /// 64-element group starting at column `k_start` (a multiple of 64), and `lane_in_group` in
    /// `0..8`.
    pub fn indices(&self, r: u32, k_start: u32, lane_in_group: u32) -> (u32, u32) {
        match self {
            Nvfp4OutputLayout::Rows(layout) => layout.indices(r, k_start, lane_in_group),
            Nvfp4OutputLayout::TileOrder(layout) => layout.indices(r, k_start, lane_in_group),
        }
    }
}

/// A cube gating a Region of a product drained into shared memory (`silu(gate) ⊙ up`) and
/// quantizing the result directly to packed NVFP4 (`e2m1` nibbles + `ue4m3` block scales + `f32`
/// per-tensor scale) in registers, without writing an intermediate float tensor to global memory.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeRegionSwigluNvfp4Microkernel {
    #[cube(comptime)]
    element: ElemType,
}

impl CubeRegionSwigluNvfp4Microkernel {
    /// Gating and NVFP4-quantizing a shared-memory Region holding `element`.
    pub fn new(element: ElemType) -> Self {
        Self { element }
    }
}

#[cube]
impl CubeRegionSwigluNvfp4Microkernel {
    /// Gate `gate` and `up` over the cube's `[bounds.box_rows, bounds.box_cols]` Region at
    /// `(bounds.row_origin, bounds.col_origin)` and write packed NVFP4 words, packed `ue4m3`
    /// block-scale words, and the `f32` per-tensor scale directly to global memory.
    ///
    /// # Assumptions
    ///
    /// - `gate` and `up` are dense, unswizzled shared-memory tiles on the same Subspace with
    ///   `bounds.box_rows * bounds.box_cols == gate.space().cells()`, `bounds.box_cols % 64 == 0`,
    ///   and vector widths dividing 8.
    /// - Every unit of the cube calls this once in uniform control flow after a cube barrier
    ///   making all writes to `gate` and `up` visible.
    /// - `PLANE_DIM` is a multiple of 8 and `CUBE_DIM` is a multiple of `PLANE_DIM`.
    /// - The device supports plane shuffle instructions (`Plane::Ops`).
    ///
    /// # Guarantees
    ///
    /// - Writes every in-bound cell inside `[0..bounds.rows, 0..bounds.cols)` to `out_words` and
    ///   `out_scales`, and unit 0 of cube 0 writes the floored per-tensor scale to
    ///   `out_global_scale[0]`.
    /// - Issues no cube barrier.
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
        out_global_scale: &mut Box<[f32]>,
    ) {
        let define!(E) = comptime!(self.element);
        let size!(G) = gate.vector_size();
        let size!(U) = up.vector_size();
        cube_region_swiglu_nvfp4_microkernel::<E, G, U>(
            gate,
            up,
            &bounds,
            bound,
            layout,
            out_words,
            out_scales,
            out_global_scale,
        )
    }
}

/// Fused in-register `silu(gate) ⊙ up` + NVFP4 quantization over a shared-memory Region.
///
/// Each 8-lane group within a plane processes one row of 64 elements per turn:
/// - Each lane reads 8 elements from `gate` and 8 from `up` (a single 128-bit SMEM read when
///   `G = U = 8` for 16-bit floats), computes `y = silu(f32(gate)) * f32(up)` in `f32` using
///   base-2 exponential (`exp2`), and tracks `local_max = max(|y|)`.
/// - Adjacent lanes exchange via `plane_shuffle_xor(local_max, 1)` to obtain the exact 16-element
///   block maximum, compute the `ue4m3` block scale relative to `coarse`, quantize the 8 elements
///   to 1 packed `u32` of 8 `e2m1` nibbles, and write it to `out_words`.
/// - Lanes `0, 2, 4, 6` of the 8-lane group pack their 4 `ue4m3` bytes into 1 `u32` on lane 0,
///   which writes it to `out_scales`.
/// - Unit 0 of cube 0 writes `out_global_scale[0] = coarse`.
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn cube_region_swiglu_nvfp4_microkernel<E: Float, G: Size, U: Size>(
    gate: &Tile,
    up: &Tile,
    bounds: &SwigluBoxBounds,
    bound: &BoundScalar,
    layout: &Nvfp4OutputLayout,
    out_words: &mut Box<[u32]>,
    out_scales: &mut Box<[u32]>,
    out_global_scale: &mut Box<[f32]>,
) {
    // Read vector widths outside `comptime!` so they expand to the sizes defined at the call site.
    let (gate_width, up_width) = (G::value(), U::value());
    let space = comptime!(gate.space());
    comptime!(assert!(
        space == up.space(),
        "cube_region_swiglu_nvfp4_microkernel: gate and up must span the same space"
    ));
    let box_m = comptime!(bounds.box_rows);
    let box_n_role = comptime!(bounds.box_cols);
    comptime!(assert!(
        box_n_role > 0
            && box_n_role.is_multiple_of(64)
            && box_m * box_n_role == space.cells(),
        "cube_region_swiglu_nvfp4_microkernel: bounds ({box_m}x{box_n_role}) must match tile cells ({}) with cols divisible by 64",
        space.cells()
    ));
    comptime!(assert!(
        8usize.is_multiple_of(gate_width) && 8usize.is_multiple_of(up_width),
        "cube_region_swiglu_nvfp4_microkernel: vector widths ({gate_width}, {up_width}) must divide 8"
    ));

    let coarse = bound.nvfp4_coarse_scale::<E>();
    let inv_coarse = 1.0f32 / coarse;
    if CUBE_POS == 0usize && UNIT_POS == 0u32 {
        out_global_scale[0usize] = coarse;
    }

    let m_start = bounds.row_origin as u32;
    let n_start = bounds.col_origin as u32;
    let m_total = bounds.rows as u32;
    let n_half = bounds.cols as u32;

    let groups_per_row = comptime!((box_n_role / 64) as u32);
    let total_groups = comptime!((box_m * (box_n_role / 64)) as u32);
    let group_id = UNIT_POS / 8u32;
    let num_groups = CUBE_DIM / 8u32;
    let lane_in_group = UNIT_POS_PLANE % 8u32;
    let group_base = UNIT_POS_PLANE - lane_in_group;
    let turns = total_groups.runtime().div_ceil(num_groups);
    let neg_log2_e = comptime!(-core::f32::consts::LOG2_E);

    for turn in 0u32..turns {
        let group_idx = turn * num_groups + group_id;
        let active = group_idx < total_groups;
        // Clamp inactive groups to 0 so every lane stays in bounds of SMEM and executes every
        // plane shuffle in uniform control flow.
        let safe_group = select(active, group_idx, 0u32);

        let g = read_eight::<E, G>(gate, safe_group, lane_in_group);
        let u = read_eight::<E, U>(up, safe_group, lane_in_group);

        let mut y = Vector::<f32, Const<8>>::empty();
        let mut local_max = 0.0f32;
        #[unroll]
        for i in 0..8usize {
            let gv = g.extract(i);
            let uv = u.extract(i);
            let val = (gv / (1.0f32 + (gv * neg_log2_e).exp2())) * uv;
            y.insert(i, val);
            local_max = max(local_max, f32::abs(val));
        }

        // Pair lanes (0,1), (2,3), (4,5), (6,7) to get the exact 16-element block maximum.
        let block_max = max(local_max, plane_shuffle_xor(local_max, 1u32));
        let wanted = block_max * comptime!(2.0f32 / 12.0f32);
        let inner = round_up_to_dtype::<f32>(wanted * inv_coarse, ScaleDtype::UE4M3);
        let effective = inner * coarse;

        let inv_effective = select(effective == 0.0f32, 0.0f32, 1.0f32 / effective);
        let codes_f32 = clamp(
            y * Vector::new(inv_effective),
            Vector::new(-6.0f32),
            Vector::new(6.0f32),
        );
        let word = u32::reinterpret(Vector::<e2m1x2, Const<4>>::cast_from(codes_f32));

        let scale_byte = u32::cast_from(u8::reinterpret(e4m3::cast_from(inner)));
        let b1 = plane_shuffle(scale_byte, group_base + 2u32);
        let b2 = plane_shuffle(scale_byte, group_base + 4u32);
        let b3 = plane_shuffle(scale_byte, group_base + 6u32);
        let packed_scales = scale_byte | (b1 << 8u32) | (b2 << 16u32) | (b3 << 24u32);

        let local_r = safe_group / groups_per_row;
        let local_k_group = safe_group % groups_per_row;
        let r = m_start + local_r;
        let k_start = n_start + local_k_group * 64u32;

        if active && r < m_total && k_start < n_half {
            let (word_idx, scale_idx) = layout.indices(r, k_start, lane_in_group);
            out_words[word_idx as usize] = word;
            if lane_in_group == 0u32 {
                out_scales[scale_idx as usize] = packed_scales;
            }
        }
    }
}

/// Reads 8 elements of `tile` for `(group, lane_in_group)` cast to `f32`, issuing `8 / W` flat
/// vector reads (a single 128-bit SMEM read when `W = 8` on 16-bit floats).
#[cube]
fn read_eight<E: Float, W: Size>(
    tile: &Tile,
    group: u32,
    lane_in_group: u32,
) -> Vector<f32, Const<8>> {
    let values = tile.flat::<E, W>();
    let width = W::value();
    let lines = comptime!(8usize / width);
    let base = ((group * 8u32 + lane_in_group) as usize) * lines;
    if comptime!(width == 8) {
        Vector::<f32, Const<8>>::cast_from(values.read(base))
    } else {
        let mut out = Vector::<f32, Const<8>>::empty();
        #[unroll]
        for l in 0..lines {
            let vec = values.read(base + l);
            #[unroll]
            for j in 0..width {
                out.insert(comptime!(l * width + j), f32::cast_from(vec.extract(j)));
            }
        }
        out
    }
}
