use super::bound::BoundScalar;
use super::layout::Nvfp4OutputLayout;
use crate::swiglu::cube::{Nvfp4Packing, SwigluBoxBounds};
use crate::swiglu::gated::silu_mul;
use cubecl::quant::scheme::ScaleDtype;
use cubecl::std::quant::round::round_up_to_dtype;
use cubecl::tile::Tile;
use cubecl::{self as cubecl, cube, e2m1x2, e4m3, prelude::*};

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
pub fn cube_region_nvfp4_swiglu_microkernel<E: Float, G: Size, U: Size>(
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
        "cube_region_nvfp4_swiglu_microkernel: gate and up must span the same space"
    ));
    let box_m = comptime!(bounds.box_rows);
    let box_n_role = comptime!(bounds.box_cols);
    let packing = comptime!(Nvfp4Packing::nvfp4());
    comptime!(assert!(
        box_n_role > 0
            && box_n_role.is_multiple_of(packing.group_value_count())
            && box_m * box_n_role == space.cells(),
        "cube_region_nvfp4_swiglu_microkernel: bounds ({box_m}x{box_n_role}) must match tile cells ({}) with cols divisible by {}",
        space.cells(),
        packing.group_value_count()
    ));
    comptime!(assert!(
        gate_width.is_power_of_two() && up_width.is_power_of_two(),
        "cube_region_nvfp4_swiglu_microkernel: vector widths ({gate_width}, {up_width}) must be powers of two"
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

/// IEEE 754 `f32` bit pattern of `+Inf`: every non-negative finite magnitude has strictly smaller
/// `u32` bits.
const F32_INF_BITS: u32 = 0x7F80_0000;

/// Largest finite `UE4M3` block scale (`0x7E`), used to clamp overflowed scaled block maxima so
/// `round_up_to_dtype` never emits `0x7F` (`NaN`).
const UE4M3_MAX_SCALE: f32 = 448.0f32;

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
        let abs_val = f32::abs(val);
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
