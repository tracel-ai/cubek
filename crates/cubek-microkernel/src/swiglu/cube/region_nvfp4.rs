use crate::swiglu::cube::{Nvfp4Packing, SwigluBoxBounds};
use crate::swiglu::gated::silu_mul;
use cubecl::ir::ElemType;
use cubecl::quant::scheme::ScaleDtype;
use cubecl::std::quant::round::round_up_to_dtype;
use cubecl::tile::Tile;
use cubecl::{self as cubecl, CubeLaunch, CubeType, IntoRuntime, cube, e2m1x2, e4m3, prelude::*};
use half::{bf16, f16};

/// The one-element calibration bound driving the per-tensor NVFP4 scale, at its own float element.
///
/// # Assumptions
///
/// - The wrapped buffer holds at least one finite element.
#[derive(CubeType, CubeLaunch, Clone)]
#[expand(derive(Clone))]
pub enum BoundScalar {
    F32(Box<[f32]>),
    F16(Box<[f16]>),
    Bf16(Box<[bf16]>),
}

/// The per-tensor NVFP4 scale derived from `largest` in `f32` under the largest value and block
/// scale of [`Nvfp4Packing::nvfp4`], floored at `f32::MIN_POSITIVE`.
#[cube]
fn nvfp4_scale_of_largest_floored(largest: f32) -> f32 {
    let packing = comptime!(Nvfp4Packing::nvfp4());
    let unfloored =
        f32::abs(largest) / comptime!(packing.largest_value() * packing.largest_block_scale());
    max(unfloored, f32::MIN_POSITIVE)
}

#[cube]
impl BoundScalar {
    /// The floored NVFP4 per-tensor scale derived from this bound's single element in `f32`.
    ///
    /// # Guarantees
    ///
    /// - Returns a strictly positive finite `f32` (`>= f32::MIN_POSITIVE`) when the bound is finite,
    ///   never overflowing `f16` intermediate arithmetic.
    pub fn nvfp4_coarse_scale(&self) -> f32 {
        let bound_f32 = match self {
            BoundScalar::F32(arr) => arr[0usize],
            BoundScalar::F16(arr) => f32::cast_from(arr[0usize]),
            BoundScalar::Bf16(arr) => f32::cast_from(arr[0usize]),
        };
        nvfp4_scale_of_largest_floored(bound_f32)
    }
}

/// Row-major packed NVFP4 layout strides.
///
/// # Assumptions
///
/// - `row_words >= cols / 8` and `row_scale_words >= cols / 64` for every row written.
#[derive(CubeType, CubeLaunch, Clone)]
#[expand(derive(Clone))]
pub struct RowsNvfp4Layout {
    pub row_words: u32,
    pub row_scale_words: u32,
}

#[cube]
impl RowsNvfp4Layout {
    /// Linear `u32` indices `(word_idx, scale_idx)` for row `r`, 64-element group starting at
    /// `k_start`, and `lane_in_group` in `0..8`.
    ///
    /// # Assumptions
    ///
    /// - `k_start` is a multiple of 64, `lane_in_group < 8`, and the resulting indices fit in
    ///   `u32`.
    ///
    /// # Guarantees
    ///
    /// - Returns the linear word and scale-word indices for `(r, k_start, lane_in_group)`.
    pub fn indices(&self, r: u32, k_start: u32, lane_in_group: u32) -> (u32, u32) {
        let word_idx = r * self.row_words + (k_start / 8u32) + lane_in_group;
        let scale_idx = r * self.row_scale_words + (k_start / 64u32);
        (word_idx, scale_idx)
    }
}

/// Row-by-row tile-order `(tile_k, tile_rows)` packed NVFP4 layout descriptor with optional strip
/// stagger.
///
/// # Assumptions
///
/// - `tile_k > 0` is a multiple of 64 and `tile_rows > 0`.
/// - `strip_words` and `strip_scale_words` are at least one full strip's word counts.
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
    /// Linear `u32` indices `(word_idx, scale_idx)` for row `r`, 64-element group starting at
    /// `k_start`, and `lane_in_group` in `0..8`.
    ///
    /// # Assumptions
    ///
    /// - `k_start` is a multiple of 64, `lane_in_group < 8`, and the resulting indices fit in
    ///   `u32`.
    ///
    /// # Guarantees
    ///
    /// - Returns the tile-order linear word and scale-word indices for `(r, k_start, lane_in_group)`.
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
    ///
    /// # Assumptions
    ///
    /// - `k_start` is a multiple of 64, `lane_in_group < 8`, the active variant's layout
    ///   assumptions hold, and the resulting indices fit in `u32`.
    ///
    /// # Guarantees
    ///
    /// - Delegates to the active layout variant and returns its `(word_idx, scale_idx)`.
    pub fn indices(&self, r: u32, k_start: u32, lane_in_group: u32) -> (u32, u32) {
        match self {
            Nvfp4OutputLayout::Rows(layout) => layout.indices(r, k_start, lane_in_group),
            Nvfp4OutputLayout::TileOrder(layout) => layout.indices(r, k_start, lane_in_group),
        }
    }
}

/// A cube gating a Region of a product drained into shared memory (`silu(gate) ⊙ up`) and
/// quantizing the result directly to packed NVFP4 (`e2m1` nibbles + `ue4m3` block scales) in
/// registers, without writing an intermediate float tensor to global memory.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeRegionSwigluNvfp4Microkernel {
    #[cube(comptime)]
    element: ElemType,
}

impl CubeRegionSwigluNvfp4Microkernel {
    /// Gating and NVFP4-quantizing a shared-memory Region holding `element`.
    ///
    /// # Guarantees
    ///
    /// - Returns a microkernel configured for shared-memory regions of `element`.
    pub fn new(element: ElemType) -> Self {
        Self { element }
    }
}

#[cube]
impl CubeRegionSwigluNvfp4Microkernel {
    /// Gate `gate` and `up` over the cube's `[bounds.box_rows, bounds.box_cols]` Region at
    /// `(bounds.row_origin, bounds.col_origin)` and write packed NVFP4 words and packed `ue4m3`
    /// block-scale words directly to global memory.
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
    ///   `out_scales` relative to `bound.nvfp4_coarse_scale()`.
    /// - Issues no cube barrier and does not read `CUBE_POS`.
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
        cube_region_swiglu_nvfp4_microkernel::<E, G, U>(
            gate, up, &bounds, bound, layout, out_words, out_scales,
        )
    }
}

/// Fused in-register `silu(gate) ⊙ up` + NVFP4 quantization over a shared-memory Region.
///
/// Each 8-lane group within a plane processes one row of 64 elements per turn:
/// - Each lane reads 8 elements from `gate` and 8 from `up`, computes
///   `y = silu(f32(gate)) * f32(up)` in `f32`, and tracks `local_max = max(|y|)`.
/// - Adjacent lanes exchange via `plane_shuffle_xor(local_max, 1)` to obtain the exact 16-element
///   block maximum, compute the `ue4m3` block scale relative to `coarse`, quantize the 8 elements
///   to 1 packed `u32` of 8 `e2m1` nibbles, and write it to `out_words`.
/// - Lanes `0, 2, 4, 6` of the 8-lane group pack their 4 `ue4m3` bytes into 1 `u32` on lane 0,
///   which writes it to `out_scales`.
#[cube]
fn cube_region_swiglu_nvfp4_microkernel<E: Float, G: Size, U: Size>(
    gate: &Tile,
    up: &Tile,
    bounds: &SwigluBoxBounds,
    bound: &BoundScalar,
    layout: &Nvfp4OutputLayout,
    out_words: &mut Box<[u32]>,
    out_scales: &mut Box<[u32]>,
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
    let packing = comptime!(Nvfp4Packing::nvfp4());
    comptime!(assert!(
        box_n_role > 0
            && box_n_role.is_multiple_of(packing.group_value_count())
            && box_m * box_n_role == space.cells(),
        "cube_region_swiglu_nvfp4_microkernel: bounds ({box_m}x{box_n_role}) must match tile cells ({}) with cols divisible by {}",
        space.cells(),
        packing.group_value_count()
    ));
    comptime!(assert!(
        gate_width.is_power_of_two() && up_width.is_power_of_two(),
        "cube_region_swiglu_nvfp4_microkernel: vector widths ({gate_width}, {up_width}) must be powers of two"
    ));

    let coarse = bound.nvfp4_coarse_scale();
    let inv_coarse = 1.0f32 / coarse;
    let m_start = bounds.row_origin as u32;
    let n_start = bounds.col_origin as u32;
    let m_total = bounds.rows as u32;
    let n_half = bounds.cols as u32;

    let groups_per_row = comptime!((box_n_role / packing.group_value_count()) as u32);
    let total_groups = comptime!((box_m * (box_n_role / packing.group_value_count())) as u32);
    let group_id = UNIT_POS / comptime!(packing.group_lane_count() as u32);
    let num_groups = CUBE_DIM / comptime!(packing.group_lane_count() as u32);
    let lane_in_group = UNIT_POS_PLANE % comptime!(packing.group_lane_count() as u32);
    let group_base = UNIT_POS_PLANE - lane_in_group;
    let turns = total_groups.runtime().div_ceil(num_groups);

    for turn in 0u32..turns {
        let group_idx = turn * num_groups + group_id;
        let active = group_idx < total_groups;
        // Clamp inactive groups to 0 so every lane stays in bounds of SMEM and executes every
        // plane shuffle in uniform control flow.
        let safe_group = select(active, group_idx, 0u32);
        let g = read_eight::<E, G>(gate, safe_group, lane_in_group);
        let u = read_eight::<E, U>(up, safe_group, lane_in_group);
        let (word, packed_scales) = quantize_eight(g, u, inv_coarse, group_base);

        let r = m_start + safe_group / groups_per_row;
        let k_start =
            n_start + (safe_group % groups_per_row) * comptime!(packing.group_value_count() as u32);
        if active && r < m_total && k_start < n_half {
            store_group(
                layout,
                r,
                k_start,
                lane_in_group,
                word,
                packed_scales,
                out_words,
                out_scales,
            );
        }
    }
}

/// Gates 8 elements in `f32`, computes the 16-element block scale via lane-pair shuffle, quantizes
/// to 1 packed `e2m1x2` `u32` word, and packs the 4 `ue4m3` block-scale bytes on lane 0.
///
/// # Assumptions
///
/// - A block spans two lanes, which one exchange under [`Nvfp4Packing`]'s partner-lane mask meets.
/// - A word of block scales holds four, so three shuffles gather the scales of a group's other
///   blocks.
/// - `group_base` is the plane lane of its group's first lane.
/// - Every lane of the group calls it in uniform control flow.
#[cube]
fn quantize_eight(
    g: Vector<f32, Const<8>>,
    u: Vector<f32, Const<8>>,
    inv_coarse: f32,
    group_base: u32,
) -> (u32, u32) {
    let packing = comptime!(Nvfp4Packing::nvfp4());
    let mut y = Vector::<f32, Const<8>>::empty();
    let mut local_max = 0.0f32;
    #[unroll]
    for i in 0..8usize {
        let val = silu_mul(g.extract(i), u.extract(i));
        y.insert(i, val);
        local_max = max(local_max, f32::abs(val));
    }

    // Pair lanes (0,1), (2,3), (4,5), (6,7) to get the exact 16-element block maximum.
    let block_max = max(
        local_max,
        plane_shuffle_xor(
            local_max,
            comptime!(packing.block_partner_lane_mask() as u32),
        ),
    );
    let wanted = block_max / comptime!(packing.largest_value());
    let inner = round_up_to_dtype::<f32>(wanted * inv_coarse, ScaleDtype::UE4M3);

    // Factor `1 / (inner * coarse)` as `(y * inv_coarse) * (1 / inner)` so small `coarse` values
    // never push `inner * coarse` into subnormal/zero and produce `1 / 0 = +Inf` (`0 * +Inf = NaN`).
    let inv_inner = select(inner == 0.0f32, 0.0f32, 1.0f32 / inner);
    let scaled = (y * Vector::new(inv_coarse)) * Vector::new(inv_inner);
    let codes_f32 = clamp(
        scaled,
        Vector::new(comptime!(-packing.largest_value())),
        Vector::new(comptime!(packing.largest_value())),
    );
    let word = u32::reinterpret(Vector::<e2m1x2, Const<4>>::cast_from(codes_f32));

    let scale_byte = u32::cast_from(u8::reinterpret(e4m3::cast_from(inner)));
    let b1 = plane_shuffle(
        scale_byte,
        group_base + comptime!(packing.block_lane_count() as u32),
    );
    let b2 = plane_shuffle(
        scale_byte,
        group_base + comptime!((2 * packing.block_lane_count()) as u32),
    );
    let b3 = plane_shuffle(
        scale_byte,
        group_base + comptime!((3 * packing.block_lane_count()) as u32),
    );
    let packed_scales = scale_byte
        | (b1 << comptime!(packing.scale_bits() as u32))
        | (b2 << comptime!((2 * packing.scale_bits()) as u32))
        | (b3 << comptime!((3 * packing.scale_bits()) as u32));
    (word, packed_scales)
}

/// Writes one lane's packed `e2m1` word and, on lane 0 of the 8-lane group, the 4-scale `u32` word.
#[cube]
fn store_group(
    layout: &Nvfp4OutputLayout,
    r: u32,
    k_start: u32,
    lane_in_group: u32,
    word: u32,
    packed_scales: u32,
    out_words: &mut Box<[u32]>,
    out_scales: &mut Box<[u32]>,
) {
    let (word_idx, scale_idx) = layout.indices(r, k_start, lane_in_group);
    out_words[word_idx as usize] = word;
    if lane_in_group == 0u32 {
        out_scales[scale_idx as usize] = packed_scales;
    }
}

/// Reads 8 elements of `tile` for `(group, lane_in_group)` cast to `f32`, supporting any
/// power-of-two vector width `W`.
#[cube]
fn read_eight<E: Float, W: Size>(
    tile: &Tile,
    group: u32,
    lane_in_group: u32,
) -> Vector<f32, Const<8>> {
    let width = W::value();
    if comptime!(width > 8) {
        read_eight_wide::<E, W>(tile, group, lane_in_group)
    } else {
        read_eight_narrow::<E, W>(tile, group, lane_in_group)
    }
}

/// Reads 8 elements when `W <= 8` divides 8 (a single vector read when `W == 8`).
#[cube]
fn read_eight_narrow<E: Float, W: Size>(
    tile: &Tile,
    group: u32,
    lane_in_group: u32,
) -> Vector<f32, Const<8>> {
    let width = W::value();
    let lines = comptime!(8usize / width);
    let base = ((group * 8u32 + lane_in_group) as usize) * lines;
    if comptime!(width == 8) {
        Vector::<f32, Const<8>>::cast_from(tile.flat::<E, W>().read(base))
    } else {
        read_eight_sublines::<E, W>(tile, base)
    }
}

/// Assembles 8 elements from `8 / W` narrower lines (`W < 8`).
#[cube]
fn read_eight_sublines<E: Float, W: Size>(tile: &Tile, base: usize) -> Vector<f32, Const<8>> {
    let values = tile.flat::<E, W>();
    let width = W::value();
    let lines = comptime!(8usize / width);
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

/// Reads 8 elements when `W > 8` is a power-of-two multiple of 8.
#[cube]
fn read_eight_wide<E: Float, W: Size>(
    tile: &Tile,
    group: u32,
    lane_in_group: u32,
) -> Vector<f32, Const<8>> {
    let values = tile.flat::<E, W>();
    let width = W::value();
    let slices_per_line = comptime!(width / 8);
    let slice_idx = (group * 8u32 + lane_in_group) as usize;
    let vec = values.read(slice_idx / slices_per_line);
    let sub = (slice_idx % slices_per_line) as u32;
    let mut out = Vector::<f32, Const<8>>::zeroed();
    #[unroll]
    for s in 0..slices_per_line {
        let pick = sub == s as u32;
        #[unroll]
        for j in 0..8usize {
            let val = f32::cast_from(vec.extract(s * 8 + j));
            out.insert(j, select(pick, val, out.extract(j)));
        }
    }
    out
}
