//! Pure symmetric quantization and dequantization codec helpers ([`QuantCodecKind`]) covering
//! 1- and 2-level `PerTensor` and arbitrary-rank N-D `BlockScaled` schemes over `Native` and
//! `PackedU32` storage.

use cubecl::ir::types::Fp8Format;
use cubecl::post_processing::minifloat::f32_to_fp8_bits;
use cubecl::quant::scheme::{
    BlockExtent, BlockScale, BlockSize, QuantScheme, QuantStore, QuantValue, ScaleDtype,
};
use cubecl::std::quant::fp4::float_to_e2m1_bits;
use cubecl::std::quant::round::round_up_to_dtype;
use cubecl::std::quant::unpack_cast_u32;
use cubecl::tile::launch::Decline;
use cubecl::{self as cubecl, cube, prelude::*};

const PACKED_NATIVE_UNSUPPORTED: &str =
    "unit quantization codec does not serve QuantStore::PackedNative";
const UNSUPPORTED_CODEC_SCHEME: &str =
    "unit quantization codec does not serve this (store, value) combination";
const UNSUPPORTED_CODEC_LEVELS: &str =
    "unit quantization codec requires 1 or 2 scale levels matching has_coarser";
const NON_FLOAT_CODEC_ELEMENT: &str =
    "unit quantization codec requires a floating-point primary element";

/// Symmetric quantization or dequantization codec selected on a map microkernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QuantCodecKind {
    /// Quantizes floating-point elements into `scheme` and writes rounded scales.
    Quantize {
        /// Target quantization scheme.
        scheme: QuantScheme,
        /// Whether a coarser second scale level accompanies the inner level.
        has_coarser: bool,
    },
    /// Dequantizes stored codes of `scheme` back to floating-point elements.
    Dequantize {
        /// Source quantization scheme.
        scheme: QuantScheme,
        /// Whether a coarser second scale level accompanies the inner level.
        has_coarser: bool,
    },
}

impl QuantCodecKind {
    /// Returns the quantization scheme carried by this codec.
    pub const fn scheme(self) -> QuantScheme {
        match self {
            Self::Quantize { scheme, .. } | Self::Dequantize { scheme, .. } => scheme,
        }
    }

    /// Returns whether a second (coarser) scale level is present.
    pub const fn has_coarser(self) -> bool {
        match self {
            Self::Quantize { has_coarser, .. } | Self::Dequantize { has_coarser, .. } => {
                has_coarser
            }
        }
    }

    /// Validates that `scheme`'s `(store, value)` pair is served by the unit codec microkernels.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] for [`QuantStore::PackedNative`] or unsupported
    /// `(QuantStore, QuantValue)` combinations.
    pub const fn admits_scheme(scheme: QuantScheme) -> Result<(), Decline> {
        match (scheme.store, scheme.value) {
            (QuantStore::PackedNative(_), _) => Err(Decline::Unserved {
                why: PACKED_NATIVE_UNSUPPORTED,
            }),
            (
                QuantStore::Native,
                QuantValue::Q8F | QuantValue::Q8S | QuantValue::E4M3 | QuantValue::E5M2,
            )
            | (
                QuantStore::PackedU32(_),
                QuantValue::Q8F
                | QuantValue::Q8S
                | QuantValue::Q4F
                | QuantValue::Q4S
                | QuantValue::Q2F
                | QuantValue::Q2S
                | QuantValue::E4M3
                | QuantValue::E5M2
                | QuantValue::E2M1,
            ) => Ok(()),
            _ => Err(Decline::Unserved {
                why: UNSUPPORTED_CODEC_SCHEME,
            }),
        }
    }

    /// Validates that this codec configuration and floating-point `element` are served by the
    /// unit codec microkernels.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] if `element` is non-float, `scheme` uses an unsupported
    /// `(store, value)` pair, or the scale level count disagrees with `has_coarser`.
    pub fn admits(self, element: ElemType) -> Result<(), Decline> {
        if !element.is_float() {
            return Err(Decline::Unserved {
                why: NON_FLOAT_CODEC_ELEMENT,
            });
        }
        let scheme = self.scheme();
        Self::admits_scheme(scheme)?;
        let expected_levels = usize::from(self.has_coarser()) + 1;
        if scheme.levels().count() != expected_levels {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_CODEC_LEVELS,
            });
        }
        Ok(())
    }
}

/// Returns the inner (finest-granularity) [`BlockScale`] level of `scheme`.
///
/// # Assumptions
///
/// - `scheme` defines at least one scale level.
///
/// # Panics
///
/// Panics if `scheme` has zero scale levels.
pub fn inner_scale_level(scheme: &QuantScheme) -> BlockScale {
    scheme
        .levels()
        .next()
        .expect("quantization scheme has at least one scale level")
}

/// Returns the coarser (second) [`BlockScale`] level of `scheme`, when present.
pub fn coarser_scale_level(scheme: &QuantScheme) -> Option<BlockScale> {
    scheme.levels().nth(1)
}

/// Returns whether `quant` stores values on the integer grid and therefore rounds with
/// `Vector::round` before clamping.
pub const fn rounds_to_integers(quant: QuantValue) -> bool {
    match quant {
        QuantValue::Q8F
        | QuantValue::Q8S
        | QuantValue::Q4F
        | QuantValue::Q4S
        | QuantValue::Q2F
        | QuantValue::Q2S
        | QuantValue::Index8
        | QuantValue::Index4
        | QuantValue::Index2 => true,
        QuantValue::E5M2
        | QuantValue::E4M3
        | QuantValue::E2M1
        | QuantValue::F32
        | QuantValue::F16
        | QuantValue::BF16 => false,
    }
}

/// Computes the flat scale offset and block-start predicate for logical element index `pos` under
/// `block_size`, reading per-axis extents from `logical_tensor` and scale strides from
/// `scale_tensor`.
///
/// # Assumptions
///
/// - When `block_size != BlockSize::TENSOR`, `logical_tensor` and `scale_tensor` have rank `rank`
///   and `logical_tensor.shape(d) > 0` for every `d in 0..rank`.
#[cube]
pub fn block_scale_address<TL: CubePrimitive, TS: CubePrimitive>(
    pos: usize,
    logical_tensor: &Tensor<TL>,
    scale_tensor: &Tensor<TS>,
    #[comptime] rank: usize,
    #[comptime] block_size: BlockSize,
) -> (usize, bool) {
    if comptime!(block_size == BlockSize::TENSOR) {
        (0usize.runtime(), pos == 0)
    } else {
        block_scale_grid_address(pos, logical_tensor, scale_tensor, rank, block_size)
    }
}

#[cube]
fn block_scale_grid_address<TL: CubePrimitive, TS: CubePrimitive>(
    pos: usize,
    logical_tensor: &Tensor<TL>,
    scale_tensor: &Tensor<TS>,
    #[comptime] rank: usize,
    #[comptime] block_size: BlockSize,
) -> (usize, bool) {
    let block_extents: Vec<BlockExtent> = block_size.extents_in_rank(rank).collect();
    let mut offs = pos;
    let mut scale_offs = 0usize.runtime();
    let mut is_start = true.runtime();

    #[unroll]
    for i in 0..rank {
        let dim = rank - i - 1;
        let dim_extent = logical_tensor.shape(dim);
        let offs_local = offs % dim_extent;
        offs /= dim_extent;
        match comptime!(block_extents[dim]) {
            BlockExtent::Values(values) => {
                let block_len = comptime!(values.get() as usize);
                scale_offs += (offs_local / block_len) * scale_tensor.stride(dim);
                is_start = is_start && offs_local.is_multiple_of(block_len);
            }
            BlockExtent::WholeAxis => {
                is_start = is_start && (offs_local == 0);
            }
        }
    }

    (scale_offs, is_start)
}

/// Maps a linear vector-line index `line_idx` into a physical buffer line offset for `tensor`
/// with compile-time `rank`, contiguity flag `is_contiguous`, and scalar vector width
/// `vector_size`.
///
/// When `is_contiguous` is true at compile time, returns `line_idx` directly with zero divisions.
#[cube]
pub fn linear_line_offset<C: CubePrimitive>(
    line_idx: usize,
    tensor: &Tensor<C>,
    #[comptime] rank: usize,
    #[comptime] is_contiguous: bool,
    #[comptime] vector_size: usize,
) -> usize {
    if is_contiguous {
        line_idx
    } else {
        let mut rem = line_idx * vector_size;
        let mut elem_offs = 0usize.runtime();
        #[unroll]
        for i in 0..rank {
            let dim = rank - i - 1;
            let ext = tensor.shape(dim);
            let coord = rem % ext;
            rem /= ext;
            elem_offs += coord * tensor.stride(dim);
        }
        elem_offs / vector_size
    }
}

/// Rounds `scale` upward to the next representable value of `dtype` and casts it to `FS`.
#[cube]
pub fn round_scale_up<F: Float, FS: CubePrimitive>(scale: F, #[comptime] dtype: ScaleDtype) -> FS {
    FS::cast_from(round_up_to_dtype::<F>(scale, dtype))
}

/// Scales `values` by the inverse of `(inner, coarser)`, snaps integer formats to whole numbers,
/// and clamps to `[range_min, range_max]`.
#[cube]
pub fn quantize_symmetric_values<F: Float, N: Size, FS: CubePrimitive>(
    values: Vector<F, N>,
    inner: FS,
    coarser: ComptimeOption<f32>,
    range_min: F,
    range_max: F,
    #[comptime] quant: QuantValue,
) -> Vector<F, N> {
    let scaled = scale_symmetric_values::<F, N, FS>(values, inner, coarser, true);
    let snapped = if comptime!(rounds_to_integers(quant)) {
        Vector::round(scaled)
    } else {
        scaled
    };
    clamp(snapped, Vector::new(range_min), Vector::new(range_max))
}

/// Reconstructs floating-point values by multiplying `values` by `(inner, coarser)`.
///
/// A two-level scheme computes the product in `f32` before narrowing back to `F` to avoid
/// subnormal underflow on the inner scale; a one-level scheme stays directly in `F`.
#[cube]
pub fn dequantize_symmetric_values<F: Float, N: Size, FS: CubePrimitive>(
    values: Vector<F, N>,
    inner: FS,
    coarser: ComptimeOption<f32>,
) -> Vector<F, N> {
    scale_symmetric_values::<F, N, FS>(values, inner, coarser, false)
}

/// Packs `num_quants` scaled and clamped values into a single integer word `QS`.
#[cube]
pub fn pack_quantized_word<F: Float, N: Size, QS: Int>(
    value: Vector<F, N>,
    #[comptime] quant: QuantValue,
) -> QS {
    let size_quant = quant.size_bits();
    let size_store = QS::size_bits().comptime();
    let num_quants = size_store / size_quant;
    let mask = (1i32 << size_quant) - 1;
    let mut packed = QS::from_int(0);

    let fields = match quant {
        QuantValue::E2M1 => float_to_e2m1_bits::<F, N>(value),
        QuantValue::E4M3 => f32_to_fp8_bits::<N>(Vector::cast_from(value), Fp8Format::E4M3),
        QuantValue::E5M2 => f32_to_fp8_bits::<N>(Vector::cast_from(value), Fp8Format::E5M2),
        QuantValue::Q8F
        | QuantValue::Q8S
        | QuantValue::Q4F
        | QuantValue::Q4S
        | QuantValue::Q2F
        | QuantValue::Q2S => Vector::<u32, N>::reinterpret(Vector::<i32, N>::cast_from(value)),
        QuantValue::F32 | QuantValue::F16 | QuantValue::BF16 => {
            comptime!(unreachable!(
                "a float format is stored native, never packed in words"
            ))
        }
        QuantValue::Index8 | QuantValue::Index4 | QuantValue::Index2 => {
            comptime!(unreachable!(
                "an index format is a codebook entry, never packed by symmetric quantization"
            ))
        }
    };

    #[unroll]
    for position in 0..num_quants {
        let offset = QS::cast_from(position * size_quant);
        let shifted = QS::cast_from(i32::cast_from(fields.extract(position)) & mask) << offset;
        packed |= shifted;
    }

    packed
}

/// Unpacks one packed integer word `QS` into `NF` floating-point values according to `scheme`.
#[cube]
pub fn unpack_quantized_word<F: Float, NF: Size, QS: Int>(
    word: QS,
    #[comptime] scheme: QuantScheme,
) -> Vector<F, NF> {
    unpack_cast_u32::<F, Const<1>, NF>(Vector::cast_from(word), ComptimeOption::new_None(), scheme)
}

#[cube]
fn scale_symmetric_values<F: Float, N: Size, FS: CubePrimitive>(
    values: Vector<F, N>,
    inner: FS,
    coarser: ComptimeOption<f32>,
    #[comptime] divide: bool,
) -> Vector<F, N> {
    #[comptime]
    match coarser {
        ComptimeOption::Some(coarser_val) => {
            let effective = Vector::new(coarser_val * f32::cast_from(inner));
            let wide = Vector::<f32, N>::cast_from(values);
            let scaled = if divide {
                wide / effective
            } else {
                wide * effective
            };
            Vector::cast_from(scaled)
        }
        ComptimeOption::None => {
            let scale = Vector::cast_from(inner);
            if divide {
                values / scale
            } else {
                values * scale
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{QuantCodecKind, coarser_scale_level, inner_scale_level, rounds_to_integers};
    use cubecl::quant::scheme::{BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype};

    #[test]
    fn integer_and_minifloat_rounding_classification_matches_format() {
        assert!(rounds_to_integers(QuantValue::Q8S));
        assert!(rounds_to_integers(QuantValue::Q4F));
        assert!(rounds_to_integers(QuantValue::Q2S));
        assert!(!rounds_to_integers(QuantValue::E4M3));
        assert!(!rounds_to_integers(QuantValue::E5M2));
        assert!(!rounds_to_integers(QuantValue::E2M1));
    }

    #[test]
    fn codec_accessors_report_scheme_and_levels() {
        let two_level = QuantScheme::nvfp4();
        let codec = QuantCodecKind::Quantize {
            scheme: two_level,
            has_coarser: true,
        };
        assert_eq!(codec.scheme(), two_level);
        assert!(codec.has_coarser());
        assert_eq!(inner_scale_level(&two_level).dtype, ScaleDtype::UE4M3);
        assert!(coarser_scale_level(&two_level).is_some());

        let one_level = QuantScheme::new(QuantValue::Q8S, QuantStore::Native)
            .with_levels([BlockScale::per_tensor(ScaleDtype::F32)]);
        assert!(coarser_scale_level(&one_level).is_none());
    }
}
