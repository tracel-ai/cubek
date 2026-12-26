use cubecl::features::AtomicUsage;
use cubecl::ir::{ElemType, FloatKind, IntKind, Type, UIntKind};
use cubecl::tile::Tile;
use cubecl::tile::launch::Decline;
use cubecl::{self as cubecl, CubeType, cube, prelude::*};
use cubek_std::Hardware;
use cubek_std::algebra::{NanOrder, TopKOrder};

use crate::reduce::ReduceWrites;

/// Number of histogram bins per 8-bit radix pass.
pub(crate) const RADIX_BIN_COUNT: usize = 256;
/// Maximum units per cube supported by the 256-bin radix top-`k` microkernels.
pub(crate) const MAX_RADIX_UNITS_COUNT: u32 = 256;
/// Minimum committed plane width needed for the two-level plane prefix scan over 256 bins
/// (`256 / width <= width`).
const MIN_PLANE_SCAN_WIDTH_COUNT: u32 = 16;

const UNSUPPORTED_INPUT_ELEM: &str =
    "radix top-k microkernel supports f32, flex32, f16, bf16, and 8/16/32-bit integer inputs";
const NON_NUMERIC_OUTPUT_ELEM: &str =
    "radix top-k output and index elements must be numeric (not bool or complex)";
const UNSUPPORTED_VALUE_OUT_ELEM: &str =
    "radix top-k value output element must be supported by OrderKey";
const SHARED_U32_ATOMICS_UNSUPPORTED: &str =
    "radix top-k microkernel requires shared u32 atomic add and load/store";

/// Operands bound by a radix top-`k` microkernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RadixTopKOperand {
    /// Input rows along `[BATCH, REDUCED]`.
    Input,
    /// Selected top-`k` output cells along `[BATCH, SLOTS]`.
    Out,
}

/// Work item describing one radix top-`k` selection problem independent of runtime `k`.
///
/// # Assumptions
///
/// - `input_elem` is a float (`F32`, `Flex32`, `F16`, `BF16`) or integer (`I8`, `I16`, `I32`,
///   `U8`, `U16`, `U32`) admitted by [`OrderKey`](crate::radix_top_k::OrderKey).
/// - `out_elem` and `index_elem` are numeric (non-bool, non-complex) elements.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RadixTopKWorkItem {
    /// Storage element type of the input rows.
    pub input_elem: ElemType,
    /// Storage element type of the primary output (`Out`: values for `Values`/`Both`, indices for
    /// `Indices`).
    pub out_elem: ElemType,
    /// Storage element type of the auxiliary index output when `writes == ReduceWrites::Both`, or
    /// `U32` otherwise.
    pub index_elem: ElemType,
    /// Whether values, indices, or both are written.
    pub writes: ReduceWrites,
    /// Output ordering applied to selected top-`k` elements.
    pub order: TopKOrder,
    /// Total ordering convention applied to IEEE floating-point NaN inputs.
    pub nan_order: NanOrder,
    /// Nominal row length along the reduced dimension, in elements.
    pub row_len_count: usize,
}

impl RadixTopKWorkItem {
    /// Returns whether `elem` can be losslessly encoded into a 32-bit radix
    /// [`OrderKey`](crate::radix_top_k::OrderKey).
    pub const fn supports_key_element(elem: ElemType) -> bool {
        matches!(
            elem,
            ElemType::Float(FloatKind::F32 | FloatKind::Flex32 | FloatKind::F16 | FloatKind::BF16)
                | ElemType::Int(IntKind::I8 | IntKind::I16 | IntKind::I32)
                | ElemType::UInt(UIntKind::U8 | UIntKind::U16 | UIntKind::U32)
        )
    }

    /// Validates that this work item's element types are served by the radix top-`k` microkernels.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] if `input_elem` cannot be encoded into a 32-bit order key, if
    /// `out_elem` or `index_elem` is non-numeric, or if a value output cannot be encoded during
    /// fallback sorting.
    pub fn admits(&self) -> Result<(), Decline> {
        if !Self::supports_key_element(self.input_elem) {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_INPUT_ELEM,
            });
        }
        if self.out_elem.is_bool()
            || self.out_elem.is_complex()
            || self.index_elem.is_bool()
            || self.index_elem.is_complex()
        {
            return Err(Decline::Unserved {
                why: NON_NUMERIC_OUTPUT_ELEM,
            });
        }
        if matches!(self.writes, ReduceWrites::Values | ReduceWrites::Both)
            && !Self::supports_key_element(self.out_elem)
        {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_VALUE_OUT_ELEM,
            });
        }
        Ok(())
    }
}

/// Prefix-scan strategy used across the 256 histogram bins and per-chunk gather compaction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SelectScan {
    /// Subgroup-accelerated exclusive prefix scan across a committed hardware plane width dividing
    /// both `256` and the cube's unit count.
    Planes {
        /// Committed hardware plane width, in units.
        width_count: u32,
    },
    /// Portable shared-memory doubling scan issuing zero subgroup operations.
    Shared,
}

impl SelectScan {
    /// Chooses [`SelectScan::Planes`] when `hw` commits to a fixed power-of-two plane width
    /// `>= 16` that divides both `256` and `units_count`, falling back cleanly to
    /// [`SelectScan::Shared`] otherwise (WebGPU, ranged-wave RDNA, CPU).
    pub fn choose(hw: &Hardware, units_count: u32) -> Self {
        match hw.plane_dim() {
            Ok(width_count)
                if width_count >= MIN_PLANE_SCAN_WIDTH_COUNT
                    && width_count.is_power_of_two()
                    && width_count <= units_count
                    && units_count.is_multiple_of(width_count)
                    && (RADIX_BIN_COUNT as u32).is_multiple_of(width_count) =>
            {
                Self::Planes { width_count }
            }
            _ => Self::Shared,
        }
    }
}

/// Threshold key and tie budget produced by MSB-first radix selection.
#[derive(CubeType, Clone, Copy, Debug, PartialEq, Eq)]
pub struct Threshold {
    /// Full 32-bit [`OrderKey`](crate::radix_top_k::OrderKey) of the `k`-th largest element.
    pub key: u32,
    /// Number of valid elements strictly greater than `key`.
    pub kept: u32,
    /// Number of valid elements equal to `key` required to reach `k` (`k - kept`).
    pub ties: u32,
}

/// Checks whether `hw` supports shared-memory `Atomic<u32>` add and load/store operations required
/// by the 256-bin radix histogram.
pub(crate) fn check_shared_u32_atomics(hw: &Hardware) -> Result<(), Decline> {
    let u32_atomic = Type::atomic(ElemType::UInt(UIntKind::U32));
    if !hw
        .properties
        .shared_atomic_type_usage(u32_atomic)
        .is_superset(AtomicUsage::Add | AtomicUsage::LoadStore)
    {
        return Err(Decline::Unserved {
            why: SHARED_U32_ATOMICS_UNSUPPORTED,
        });
    }
    Ok(())
}

/// Resolves the power-of-two cube unit count `<= 256` admitted by `hw` for `requested_units_count`.
pub(crate) fn resolve_units_count(hw: &Hardware, requested_units_count: u32) -> u32 {
    let limits = &hw.properties.hardware;
    let cap = requested_units_count
        .min(limits.max_units_per_cube)
        .min(limits.max_cube_dim.0)
        .clamp(1, MAX_RADIX_UNITS_COUNT);
    1u32 << cap.ilog2()
}

/// Smallest power of two `>= n` (for `n >= 1`).
#[cube]
pub(crate) fn next_power_of_two_usize(n: usize) -> usize {
    let mut m = 1usize;
    while m < n {
        m <<= 1usize;
    }
    m
}

/// Deterministic sentinel written to unfilled value slots when `k > row_len`: `-inf` for floats,
/// `MIN` for signed integers, and `0` for unsigned integers.
#[cube]
pub(crate) fn value_sentinel<E: Numeric>() -> E {
    let elem = elem_type_of::<E>();
    if comptime!(elem.is_float()) {
        E::cast_from(f32::reinterpret(0xFF80_0000u32))
    } else {
        E::min_value()
    }
}

/// Writes one selected `(value, orig_idx)` pair to `out` (and `indices` when `ReduceWrites::Both`)
/// at output slot `slot`.
#[cube]
pub(crate) fn write_selected_slot<In: Numeric, Out: Numeric, Idx: Numeric>(
    out: &mut Tile,
    indices: &ComptimeOption<Tile>,
    slot: usize,
    value: In,
    orig_idx: u32,
    #[comptime] writes: ReduceWrites,
) {
    match comptime!(writes) {
        ReduceWrites::Values => {
            out.flat_mut::<Out, Const<1>>()
                .write(slot, Vector::new(Out::cast_from(value)));
        }
        ReduceWrites::Indices => {
            out.flat_mut::<Out, Const<1>>()
                .write(slot, Vector::new(Out::cast_from(orig_idx)));
        }
        ReduceWrites::Both => {
            out.flat_mut::<Out, Const<1>>()
                .write(slot, Vector::new(Out::cast_from(value)));
            #[comptime]
            if let ComptimeOption::Some(mut idx_tile) = indices.clone() {
                idx_tile
                    .flat_mut::<Idx, Const<1>>()
                    .write(slot, Vector::new(Idx::cast_from(orig_idx)));
            }
        }
    }
}

/// Fills output slots `[start_slot .. slot_cap)` in parallel across the cube with deterministic
/// sentinels (`-inf` / `MIN` / `0` for values, `u32::MAX` for indices).
#[cube]
pub(crate) fn fill_sentinel_slots<Out: Numeric, Idx: Numeric>(
    out: &mut Tile,
    indices: &ComptimeOption<Tile>,
    start_slot: usize,
    slot_cap: usize,
    #[comptime] units: u32,
    #[comptime] writes: ReduceWrites,
) {
    let mut slot = start_slot + UNIT_POS as usize;
    while slot < slot_cap {
        match comptime!(writes) {
            ReduceWrites::Values => {
                out.flat_mut::<Out, Const<1>>()
                    .write(slot, Vector::new(value_sentinel::<Out>()));
            }
            ReduceWrites::Indices => {
                out.flat_mut::<Out, Const<1>>()
                    .write(slot, Vector::new(Out::cast_from(u32::MAX)));
            }
            ReduceWrites::Both => {
                out.flat_mut::<Out, Const<1>>()
                    .write(slot, Vector::new(value_sentinel::<Out>()));
                #[comptime]
                if let ComptimeOption::Some(mut idx_tile) = indices.clone() {
                    idx_tile
                        .flat_mut::<Idx, Const<1>>()
                        .write(slot, Vector::new(Idx::cast_from(u32::MAX)));
                }
            }
        }
        slot += units as usize;
    }
}
