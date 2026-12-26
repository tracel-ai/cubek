use cubecl::ir::{ElemType, FloatKind, IntKind, UIntKind};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};
use cubek_std::algebra::NanOrder;

const F32_SIGN_BIT: u32 = 0x8000_0000;
const F32_ABS_MASK: u32 = 0x7FFF_FFFF;
const F32_INF_BITS: u32 = 0x7F80_0000;
const F32_ALL_ONES: u32 = 0xFFFF_FFFF;
const F16_KEY_MASK: u32 = 0xFFFF_FF00;
const BF16_KEY_MASK: u32 = 0xFFFF_0000;

/// Order-preserving codec mapping floating-point (`BF16`, `F16`, `F32`, `Flex32`) and integer
/// (`I8`, `I16`, `I32`, `U8`, `U16`, `U32`) scalars into unsigned 32-bit radix keys aligned to the
/// most-significant bytes.
///
/// # Assumptions
///
/// - The encoded element type is supported by
///   [`RadixTopKWorkItem::supports_key_element`](crate::radix_top_k::RadixTopKWorkItem::supports_key_element).
///
/// # Guarantees
///
/// - Strictly monotonic across `-inf`, negative normals and subnormals, `0.0`, positive subnormals
///   and normals, and `+inf`, with `-0.0` normalized to `+0.0` (`0x8000_0000`) so signed zeroes
///   tie by lowest source index.
/// - Every NaN maps to the canonical highest key (strictly greater than `+inf`) under
///   [`NanOrder::Highest`] or to `0` (strictly less than `-inf`) under [`NanOrder::Lowest`].
/// - Trailing bytes below the top [`pass_count`](Self::pass_count) bytes are always zero, so
///   running `pass_count` MSB-first 8-bit passes recovers the exact full key.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct OrderKey {
    #[cube(comptime)]
    nan_order: NanOrder,
}

impl OrderKey {
    /// Creates an order-key codec honoring `nan_order`.
    pub const fn new(nan_order: NanOrder) -> Self {
        Self { nan_order }
    }

    /// Returns the NaN ordering convention applied by this codec.
    pub const fn nan_order(&self) -> NanOrder {
        self.nan_order
    }

    /// Returns the minimal number of MSB-first 8-bit radix passes needed to resolve `elem`.
    pub const fn pass_count(elem: ElemType) -> u32 {
        match elem {
            ElemType::Int(IntKind::I8) | ElemType::UInt(UIntKind::U8) => 1,
            ElemType::Float(FloatKind::BF16)
            | ElemType::Int(IntKind::I16)
            | ElemType::UInt(UIntKind::U16) => 2,
            ElemType::Float(FloatKind::F16) => 3,
            ElemType::Float(FloatKind::F32 | FloatKind::Flex32)
            | ElemType::Int(IntKind::I32)
            | ElemType::UInt(UIntKind::U32) => 4,
            _ => 4,
        }
    }

    /// Host mirror encoding an `f32` value into its order-preserving 32-bit key under `nan_order`.
    pub const fn encode_f32(value: f32, nan_order: NanOrder) -> u32 {
        encode_f32_bits_host(value.to_bits(), nan_order)
    }

    /// Host mirror encoding an `f16` bit pattern (`u16`) into its order-preserving 32-bit key
    /// (top 3 bytes significant, low byte zero) under `nan_order`.
    pub fn encode_f16(value: f32, nan_order: NanOrder) -> u32 {
        Self::encode_f32(value, nan_order) & F16_KEY_MASK
    }

    /// Host mirror encoding a `bf16` value (widened to `f32`) into its order-preserving 32-bit key
    /// (top 2 bytes significant, low 2 bytes zero) under `nan_order`.
    pub fn encode_bf16(value: f32, nan_order: NanOrder) -> u32 {
        Self::encode_f32(value, nan_order) & BF16_KEY_MASK
    }
}

#[cube]
impl OrderKey {
    /// Encodes `value` into its order-preserving 32-bit unsigned radix key on the device.
    pub fn encode<E: Numeric>(&self, value: E) -> u32 {
        encode_device::<E>(value, self.nan_order)
    }
}

const fn encode_f32_bits_host(bits: u32, nan_order: NanOrder) -> u32 {
    if (bits & F32_ABS_MASK) > F32_INF_BITS {
        return match nan_order {
            NanOrder::Highest => F32_ALL_ONES,
            NanOrder::Lowest => 0,
        };
    }
    let norm = if bits == F32_SIGN_BIT { 0 } else { bits };
    let mask = if (norm & F32_SIGN_BIT) != 0 {
        F32_ALL_ONES
    } else {
        F32_SIGN_BIT
    };
    norm ^ mask
}

#[cube]
fn encode_f32_device(value: f32, #[comptime] nan_order: NanOrder) -> u32 {
    let bits = u32::reinterpret(value);
    let is_nan = (bits & F32_ABS_MASK) > F32_INF_BITS;
    let norm = select(bits == F32_SIGN_BIT, 0u32, bits);
    let mask = select((norm & F32_SIGN_BIT) != 0u32, F32_ALL_ONES, F32_SIGN_BIT);
    let ordered = norm ^ mask;
    let nan_key = comptime!(match nan_order {
        NanOrder::Highest => F32_ALL_ONES,
        NanOrder::Lowest => 0u32,
    });
    select(is_nan, nan_key, ordered)
}

#[cube]
fn encode_device<E: Numeric>(value: E, #[comptime] nan_order: NanOrder) -> u32 {
    let elem = elem_type_of::<E>();
    match comptime!(elem) {
        ElemType::Float(FloatKind::F32 | FloatKind::Flex32) => {
            encode_f32_device(f32::cast_from(value), nan_order)
        }
        ElemType::Float(FloatKind::F16) => {
            encode_f32_device(f32::cast_from(value), nan_order) & F16_KEY_MASK
        }
        ElemType::Float(FloatKind::BF16) => {
            encode_f32_device(f32::cast_from(value), nan_order) & BF16_KEY_MASK
        }
        ElemType::Int(IntKind::I8) => u32::cast_from(i32::cast_from(value) + 128i32) << 24u32,
        ElemType::Int(IntKind::I16) => u32::cast_from(i32::cast_from(value) + 32768i32) << 16u32,
        ElemType::Int(IntKind::I32) => u32::reinterpret(i32::cast_from(value)) ^ F32_SIGN_BIT,
        ElemType::UInt(UIntKind::U8) => u32::cast_from(value) << 24u32,
        ElemType::UInt(UIntKind::U16) => u32::cast_from(value) << 16u32,
        ElemType::UInt(UIntKind::U32) => u32::cast_from(value),
        _ => 0u32,
    }
}

#[cfg(test)]
mod tests {
    use super::OrderKey;
    use cubecl::ir::{ElemType, FloatKind, IntKind, UIntKind};
    use cubek_std::algebra::NanOrder;

    #[test]
    fn pass_counts_are_minimal_per_element_type() {
        assert_eq!(OrderKey::pass_count(ElemType::Int(IntKind::I8)), 1);
        assert_eq!(OrderKey::pass_count(ElemType::UInt(UIntKind::U8)), 1);
        assert_eq!(OrderKey::pass_count(ElemType::Float(FloatKind::BF16)), 2);
        assert_eq!(OrderKey::pass_count(ElemType::Int(IntKind::I16)), 2);
        assert_eq!(OrderKey::pass_count(ElemType::UInt(UIntKind::U16)), 2);
        assert_eq!(OrderKey::pass_count(ElemType::Float(FloatKind::F16)), 3);
        assert_eq!(OrderKey::pass_count(ElemType::Float(FloatKind::F32)), 4);
        assert_eq!(OrderKey::pass_count(ElemType::Float(FloatKind::Flex32)), 4);
        assert_eq!(OrderKey::pass_count(ElemType::Int(IntKind::I32)), 4);
        assert_eq!(OrderKey::pass_count(ElemType::UInt(UIntKind::U32)), 4);
    }

    #[test]
    fn f32_keys_are_strictly_monotonic_with_signed_zero_tied_and_nan_ordered() {
        let neg_subnormal = f32::from_bits(0x8000_0001);
        let pos_subnormal = f32::from_bits(0x0000_0001);
        let ordered = [
            f32::NEG_INFINITY,
            -f32::MAX,
            -1024.5,
            -1.0,
            -f32::MIN_POSITIVE,
            neg_subnormal,
            0.0,
            pos_subnormal,
            f32::MIN_POSITIVE,
            1.0,
            1024.5,
            f32::MAX,
            f32::INFINITY,
        ];
        for nan_order in [NanOrder::Highest, NanOrder::Lowest] {
            let keys: Vec<u32> = ordered
                .iter()
                .map(|&v| OrderKey::encode_f32(v, nan_order))
                .collect();
            for pair in keys.windows(2) {
                assert!(pair[0] < pair[1], "strict monotonicity failed: {pair:?}");
            }
            assert_eq!(
                OrderKey::encode_f32(-0.0, nan_order),
                0x8000_0000,
                "-0.0 must normalize to 0x8000_0000"
            );
            assert_eq!(
                OrderKey::encode_f32(0.0, nan_order),
                OrderKey::encode_f32(-0.0, nan_order)
            );
        }

        let quiet_nan = f32::NAN;
        let neg_nan = f32::from_bits(0xFFC0_0001);
        let sig_nan = f32::from_bits(0x7F80_0001);
        let pos_inf_key = OrderKey::encode_f32(f32::INFINITY, NanOrder::Highest);
        let neg_inf_key = OrderKey::encode_f32(f32::NEG_INFINITY, NanOrder::Lowest);
        for nan in [quiet_nan, neg_nan, sig_nan] {
            let hi = OrderKey::encode_f32(nan, NanOrder::Highest);
            assert!(hi > pos_inf_key, "NanOrder::Highest must rank NaN > +inf");
            assert_eq!(hi, OrderKey::encode_f32(quiet_nan, NanOrder::Highest));

            let lo = OrderKey::encode_f32(nan, NanOrder::Lowest);
            assert!(lo < neg_inf_key, "NanOrder::Lowest must rank NaN < -inf");
            assert_eq!(lo, 0);
        }
    }

    #[test]
    fn f16_and_bf16_keys_are_exhaustively_monotonic_with_zero_trailing_bytes() {
        let mut f16_vals: Vec<f32> = (0u16..=u16::MAX)
            .map(|bits| half::f16::from_bits(bits).to_f32())
            .filter(|v| !v.is_nan())
            .collect();
        f16_vals.sort_by(|a, b| a.total_cmp(b));
        for pair in f16_vals.windows(2) {
            let ka = OrderKey::encode_f16(pair[0], NanOrder::Highest);
            let kb = OrderKey::encode_f16(pair[1], NanOrder::Highest);
            assert_eq!(ka & 0xFF, 0, "f16 key must leave low byte zero");
            assert_eq!(kb & 0xFF, 0, "f16 key must leave low byte zero");
            if pair[0] == pair[1] {
                assert_eq!(ka, kb, "signed zeroes must tie for f16");
            } else {
                assert!(
                    ka < kb,
                    "f16 monotonicity violated: {} ({ka:#x}) vs {} ({kb:#x})",
                    pair[0],
                    pair[1]
                );
            }
        }
        assert!(
            OrderKey::encode_f16(f32::NAN, NanOrder::Highest)
                > OrderKey::encode_f16(f32::INFINITY, NanOrder::Highest)
        );
        assert!(
            OrderKey::encode_f16(f32::NAN, NanOrder::Lowest)
                < OrderKey::encode_f16(f32::NEG_INFINITY, NanOrder::Lowest)
        );

        let mut bf16_vals: Vec<f32> = (0u16..=u16::MAX)
            .map(|bits| half::bf16::from_bits(bits).to_f32())
            .filter(|v| !v.is_nan())
            .collect();
        bf16_vals.sort_by(|a, b| a.total_cmp(b));
        for pair in bf16_vals.windows(2) {
            let ka = OrderKey::encode_bf16(pair[0], NanOrder::Highest);
            let kb = OrderKey::encode_bf16(pair[1], NanOrder::Highest);
            assert_eq!(ka & 0xFFFF, 0, "bf16 key must leave low 16 bits zero");
            assert_eq!(kb & 0xFFFF, 0, "bf16 key must leave low 16 bits zero");
            if pair[0] == pair[1] {
                assert_eq!(ka, kb, "signed zeroes must tie for bf16");
            } else {
                assert!(
                    ka < kb,
                    "bf16 monotonicity violated: {} ({ka:#x}) vs {} ({kb:#x})",
                    pair[0],
                    pair[1]
                );
            }
        }
        assert!(
            OrderKey::encode_bf16(f32::NAN, NanOrder::Highest)
                > OrderKey::encode_bf16(f32::INFINITY, NanOrder::Highest)
        );
        assert!(
            OrderKey::encode_bf16(f32::NAN, NanOrder::Lowest)
                < OrderKey::encode_bf16(f32::NEG_INFINITY, NanOrder::Lowest)
        );
    }
}
