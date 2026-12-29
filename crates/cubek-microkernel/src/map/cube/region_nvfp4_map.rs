use super::region_bounds::{RegionBoxBounds, build_region_views};
use crate::map::{MapProgram, eval_program_f32};
use crate::row_store::{BoundScalar, Nvfp4OutputLayout, Nvfp4Packing};
use cubecl::ir::ElemType;
use cubecl::quant::scheme::ScaleDtype;
use cubecl::std::quant::round::round_up_to_dtype;
use cubecl::tile::Tile;
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, e2m1x2, e4m3, prelude::*};

/// IEEE 754 `f32` bit pattern of `+Inf`: every non-negative finite magnitude has strictly smaller
/// `u32` bits.
const F32_INF_BITS: u32 = 0x7F80_0000;

/// Largest finite `UE4M3` block scale (`0x7E`), used to clamp overflowed scaled block maxima so
/// `round_up_to_dtype` never emits `0x7F` (`NaN`).
const UE4M3_MAX_SCALE: f32 = 448.0f32;

/// A cube evaluating a compile-time [`MapProgram`] over a Region drained into shared memory and
/// quantizing the result directly to packed NVFP4 (`e2m1` nibbles + `ue4m3` block scales) in
/// registers, without writing an intermediate float tensor to global memory.
///
/// # Assumptions
///
/// - The device converts to `e2m1x2` and `e4m3` and supports plane shuffles, as
///   [`map`](Self::map) states with its other Assumptions.
///
/// # Guarantees
///
/// - Evaluates every active step of the configured [`MapProgram`] in `f32` and encodes every
///   in-bound 64-element group of the Region once, saturating values to the NVFP4 range.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeRegionNvfp4MapMicrokernel {
    #[cube(comptime)]
    element: ElemType,
    #[cube(comptime)]
    program: MapProgram,
}

impl CubeRegionNvfp4MapMicrokernel {
    /// Creates a cube region NVFP4 map microkernel reading `element` and executing `program`.
    pub const fn new(element: ElemType, program: MapProgram) -> Self {
        Self { element, program }
    }

    /// Input element type read from the region tiles.
    pub const fn element(&self) -> ElemType {
        self.element
    }

    /// Compile-time bytecode executed over each element before NVFP4 quantization.
    pub const fn program(&self) -> MapProgram {
        self.program
    }
}

#[cube]
impl CubeRegionNvfp4MapMicrokernel {
    /// Evaluates the configured [`MapProgram`] over `(in0, in1, in2, in3)` and optional `scalar0`
    /// across the cube's `[bounds.box_row_count, bounds.box_col_count]` Region at
    /// `(bounds.row_origin, bounds.col_origin)`, writing packed NVFP4 words and packed `ue4m3`
    /// block-scale words directly to global memory.
    ///
    /// The Scope Instance is one cube: each 8-lane group of a plane takes a 64-element group of a
    /// row a turn, its lanes meeting through plane shuffles, and every lane writes its word of
    /// `out_words`, the group's first its word of `out_scales`. It issues no cube barrier and does
    /// not read `CUBE_POS`.
    ///
    /// # Assumptions
    ///
    /// - The configured program has `input_count` in `1..=MAX_MAP_INPUT_COUNT`, references operand
    ///   `0` (`in0`), and every active `operand_index` in `1..=3` names a `ComptimeOption::Some`
    ///   tile. `scalar0` is `Some` iff the program reads `Scalar0`.
    /// - After applying each view's optional role restriction, every active input view is a dense,
    ///   unswizzled memory tile on the same Subspace holding finite float values of the facade's
    ///   element type, with `bounds.box_row_count * bounds.box_col_count == view.space().cells()`,
    ///   `bounds.box_col_count % 64 == 0`, `bounds.col_count % 64 == 0`,
    ///   `bounds.col_origin % 64 == 0`, and positive power-of-two vector widths.
    /// - Every unit of the cube calls this once in uniform control flow after a cube barrier
    ///   making all writes into the input tiles visible.
    /// - `PLANE_DIM` is a positive multiple of 8 and `CUBE_DIM` is a positive multiple of
    ///   `PLANE_DIM`.
    /// - The device supports plane shuffle instructions (`Plane::Ops`) and `e2m1x2`/`e4m3`
    ///   conversions.
    /// - `out_words` and `out_scales` are sized for `layout` over
    ///   `[0..bounds.row_count, 0..bounds.col_count)`, every computed linear index fits in `u32`,
    ///   and `bound`, `out_words`, and `out_scales` do not alias.
    ///
    /// # Guarantees
    ///
    /// - Writes every in-bound cell inside `[0..bounds.row_count, 0..bounds.col_count)` to
    ///   `out_words` and `out_scales` relative to the per-tensor scale `bound` gives.
    /// - Where `bound` is below the largest magnitude the cube computes, a block whose scale would
    ///   pass the largest `ue4m3` (448) takes 448, and its values clamp at 6 of it, the largest
    ///   `e2m1`: the block saturates, finite, never infinite or NaN.
    ///
    /// # Panics
    ///
    /// At expansion if active input views span different spaces, `bounds` does not match the
    /// views' cell count with `box_col_count` a positive multiple of 64, or any input view's
    /// vector width is not a power of two.
    #[allow(clippy::too_many_arguments)]
    pub fn map(
        &self,
        in0: &Tile,
        in1: &ComptimeOption<Tile>,
        in2: &ComptimeOption<Tile>,
        in3: &ComptimeOption<Tile>,
        scalar0: ComptimeOption<f32>,
        bounds: RegionBoxBounds,
        bound: &BoundScalar,
        layout: &Nvfp4OutputLayout,
        out_words: &mut Box<[u32]>,
        out_scales: &mut Box<[u32]>,
    ) {
        let define!(E) = comptime!(self.element);
        cube_region_nvfp4_map_microkernel::<E>(
            in0,
            in1,
            in2,
            in3,
            scalar0,
            &bounds,
            bound,
            layout,
            out_words,
            out_scales,
            comptime!(self.program),
        )
    }
}

/// Fused in-register [`MapProgram`] evaluation + NVFP4 quantization over a shared-memory Region.
///
/// Each 8-lane group within a plane processes one row of 64 elements per turn:
/// - Each lane reads 8 elements per active input view, evaluates `program` in `f32` via
///   [`eval_program_f32`], and tracks `local_max = max(|y|)`.
/// - Adjacent lanes exchange via `plane_shuffle_xor(local_max, 1)` to obtain the exact 16-element
///   block maximum, compute the `ue4m3` block scale relative to `coarse`, quantize the 8 elements
///   to 1 packed `u32` of 8 `e2m1` nibbles, and write it to `out_words`.
/// - Lanes `0, 2, 4, 6` of the 8-lane group pack their 4 `ue4m3` bytes into 1 `u32` on lane 0,
///   which writes it to `out_scales`.
#[cube]
fn cube_region_nvfp4_map_microkernel<E: Float>(
    in0: &Tile,
    in1: &ComptimeOption<Tile>,
    in2: &ComptimeOption<Tile>,
    in3: &ComptimeOption<Tile>,
    scalar0: ComptimeOption<f32>,
    bounds: &RegionBoxBounds,
    bound: &BoundScalar,
    layout: &Nvfp4OutputLayout,
    out_words: &mut Box<[u32]>,
    out_scales: &mut Box<[u32]>,
    #[comptime] program: MapProgram,
) {
    let views = build_region_views(in0, in1, in2, in3, program);
    let first_view = views.index(0usize);
    let space = comptime!(first_view.space());
    #[unroll]
    for input_idx in 0..program.input_count {
        let view = views.index(input_idx);
        let width = view.vector_size();
        let view_space = comptime!(view.space());
        comptime!(assert!(
            view_space == space,
            "cube_region_nvfp4_map_microkernel: every input view must span the same space"
        ));
        comptime!(assert!(
            width.is_power_of_two(),
            "cube_region_nvfp4_map_microkernel: input vector width ({width}) must be a power of two"
        ));
    }
    let box_m = comptime!(bounds.box_row_count);
    let box_n = comptime!(bounds.box_col_count);
    let packing = comptime!(Nvfp4Packing::nvfp4());
    comptime!(assert!(
        box_n > 0
            && box_n.is_multiple_of(packing.group_value_count())
            && box_m * box_n == space.cells(),
        "cube_region_nvfp4_map_microkernel: bounds ({box_m}x{box_n}) must match tile cells ({}) with cols divisible by {}",
        space.cells(),
        packing.group_value_count()
    ));

    let coarse = bound.nvfp4_coarse_scale();
    let inv_coarse = 1.0f32 / coarse;
    let m_start = bounds.row_origin as u32;
    let n_start = bounds.col_origin as u32;
    let m_total = bounds.row_count as u32;
    let n_total = bounds.col_count as u32;

    let groups_per_row = comptime!((box_n / packing.group_value_count()) as u32);
    let total_groups = comptime!((box_m * (box_n / packing.group_value_count())) as u32);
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
        let y = eval_eight::<E>(&views, safe_group, lane_in_group, scalar0, program);
        let (word, packed_scales) = quantize_eight(y, inv_coarse, group_base);

        let r = m_start + safe_group / groups_per_row;
        let k_start =
            n_start + (safe_group % groups_per_row) * comptime!(packing.group_value_count() as u32);
        if active && r < m_total && k_start < n_total {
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

#[cube]
fn eval_eight<E: Float>(
    views: &Sequence<Tile>,
    group: u32,
    lane_in_group: u32,
    scalar0: ComptimeOption<f32>,
    #[comptime] program: MapProgram,
) -> Vector<f32, Const<8>> {
    let mut loaded = Sequence::<Vector<f32, Const<8>>>::new();
    #[unroll]
    for input_idx in 0..program.input_count {
        let view = views.index(input_idx);
        let size!(W) = view.vector_size();
        loaded.push(read_eight::<E, W>(view, group, lane_in_group));
    }
    eval_program_f32::<Const<8>>(&loaded, scalar0, program)
}

/// Computes the 16-element block scale via lane-pair shuffle over `y`, quantizes to 1 packed
/// `e2m1x2` `u32` word, and packs the 4 `ue4m3` block-scale bytes on lane 0.
///
/// # Assumptions
///
/// - A block spans two lanes, which one exchange under [`Nvfp4Packing`]'s partner-lane mask meets.
/// - A word of block scales holds four, so three shuffles gather the scales of a group's other
///   blocks.
/// - `group_base` is the plane lane of its group's first lane.
/// - Every lane of the group calls it in uniform control flow.
#[cube]
fn quantize_eight(y: Vector<f32, Const<8>>, inv_coarse: f32, group_base: u32) -> (u32, u32) {
    let packing = comptime!(Nvfp4Packing::nvfp4());
    let mut local_max = 0.0f32;
    #[unroll]
    for i in 0..8usize {
        let abs_val = f32::abs(y.extract(i));
        let finite_abs = select(u32::reinterpret(abs_val) < F32_INF_BITS, abs_val, 0.0f32);
        local_max = max(local_max, finite_abs);
    }

    // Pair lanes (0,1), (2,3), (4,5), (6,7) to get the exact 16-element block maximum.
    let block_max = max(
        local_max,
        plane_shuffle_xor(
            local_max,
            comptime!(packing.block_partner_lane_mask() as u32),
        ),
    );
    let wanted = block_max / packing.largest_value();
    let scaled_wanted = wanted * inv_coarse;
    let safe_wanted = select(
        u32::reinterpret(scaled_wanted) < F32_INF_BITS,
        scaled_wanted,
        UE4M3_MAX_SCALE,
    );
    let inner = round_up_to_dtype::<f32>(safe_wanted, ScaleDtype::UE4M3);

    // Factor `1 / (inner * coarse)` as `(y * inv_coarse) * (1 / inner)` so small `coarse` values
    // never push `inner * coarse` into subnormal/zero and produce `1 / 0 = +Inf` (`0 * +Inf = NaN`).
    let inv_inner = select(inner == 0.0f32, 0.0f32, 1.0f32 / inner);
    let scaled = (y * Vector::new(inv_coarse)) * Vector::new(inv_inner);
    let codes_f32 = clamp(
        scaled,
        Vector::new(-packing.largest_value()),
        Vector::new(packing.largest_value()),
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::map::{
        MAX_MAP_INPUT_COUNT, MAX_MAP_STEP_COUNT, MapInputView, MapOperand, MapStep, MapStepOp,
    };
    use cubecl::ir::FloatKind;

    #[test]
    fn facade_exposes_configured_element_and_program() {
        let mut inputs = [MapInputView::UNUSED; MAX_MAP_INPUT_COUNT];
        inputs[0] = MapInputView {
            operand_index: 0,
            restricted_dim: None,
        };
        let mut steps = [MapStep::UNUSED; MAX_MAP_STEP_COUNT];
        steps[0] = MapStep {
            op: MapStepOp::Silu,
            lhs: MapOperand::Input(0),
            rhs: MapOperand::Unused,
        };
        let program = MapProgram {
            input_count: 1,
            inputs,
            step_count: 1,
            steps,
            output_step_index: 0,
            has_scalar_input: false,
        };
        let elem = ElemType::Float(FloatKind::BF16);
        let mk = CubeRegionNvfp4MapMicrokernel::new(elem, program);
        assert_eq!(mk.element(), elem);
        assert_eq!(mk.program(), program);
    }
}
