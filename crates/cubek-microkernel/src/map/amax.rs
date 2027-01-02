use cubecl::tile::Monoid;
use cubecl::{self as cubecl, cube, prelude::*};

/// IEEE 754 `f32` bit pattern of `+Inf`: every non-negative finite magnitude has strictly smaller
/// `u32` bits.
pub const F32_INF_BITS: u32 = 0x7F80_0000;

/// Elementwise finite magnitude of `value`: replaces `±Inf` and `NaN` lanes with `0.0` while
/// preserving every finite lane's absolute value.
///
/// # Assumptions
///
/// - Every finite magnitude of `E` is representable as a finite `f32` (`f32::cast_from(|value[i]|)`
///   is finite whenever `value[i]` is finite).
///
/// # Guarantees
///
/// - Every finite lane `i` yields `|value[i]|`.
/// - Every `+Inf`, `-Inf`, or `NaN` lane yields `0.0`.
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

/// Largest finite magnitude across all lanes of `value`, returned as a non-negative `f32`.
///
/// # Assumptions
///
/// - Every finite magnitude of `E` is representable as a finite `f32` (`f32::cast_from(|value[i]|)`
///   is finite whenever `value[i]` is finite).
///
/// # Guarantees
///
/// - Returns `max_{i} |value[i]|` over all finite lanes in `f32`, or `0.0` when every lane is
///   `±Inf` or `NaN`.
#[cube(harness)]
pub fn finite_max_abs<E: Float, V: Size>(value: Vector<E, V>) -> f32 {
    let abs = Vector::<f32, V>::cast_from(finite_abs::<E, V>(value));
    Monoid::reduce::<f32, V>(abs, V::value(), Monoid::Max)
}

/// Atomically raises `amax[0]` (the bit pattern of a non-negative `f32`) to at least `bits` when
/// `bits` encodes a strictly positive finite magnitude.
///
/// # Assumptions
///
/// - `amax` holds at least one `Atomic<u32>` word initialized to the bit pattern of a finite
///   non-negative `f32` with cleared sign bit (`< F32_INF_BITS`, typically `0`), and its value is
///   monotonically non-decreasing throughout the launch.
/// - The device supports global `Atomic<u32>` `fetch_max`.
///
/// # Guarantees
///
/// - Issues no atomic operation when `bits` is `0` or non-finite (`>= F32_INF_BITS`).
#[cube]
pub fn raise_global_amax_bits(amax: &[Atomic<u32>], bits: u32) {
    if bits > 0u32 && bits < F32_INF_BITS {
        amax[0usize].fetch_max(bits);
    }
}

/// Atomically raises `amax[0]` to at least `value` when `value` is a strictly positive finite
/// `f32`, skipping the global atomic `fetch_max` whenever `amax[0]` already holds at least
/// `value`.
///
/// # Assumptions
///
/// - `amax` holds at least one `Atomic<u32>` word initialized to the bit pattern of a finite
///   non-negative `f32` with cleared sign bit (`< F32_INF_BITS`, typically `0`), and its value is
///   monotonically non-decreasing throughout the launch.
/// - The device supports global `Atomic<u32>` `load` and `fetch_max`.
///
/// # Guarantees
///
/// - Raises `amax[0]` to at least `u32::reinterpret(value)` whenever `value` is strictly positive
///   and finite, issuing no `fetch_max` when `amax[0]` already exceeds or equals it.
#[cube]
pub fn raise_global_amax_prechecked(amax: &[Atomic<u32>], value: f32) {
    let bits = u32::reinterpret(value);
    if bits > 0u32 && bits < F32_INF_BITS {
        raise_global_amax_if_larger(amax, bits);
    }
}

#[cube]
fn raise_global_amax_if_larger(amax: &[Atomic<u32>], bits: u32) {
    if bits > amax[0usize].load() {
        amax[0usize].fetch_max(bits);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::TestRuntime;

    #[cube(harness)]
    fn raise_bits_harness(initial: u32, bits: u32) -> u32 {
        let amax = Shared::<[Atomic<u32>]>::new_slice(1usize);
        amax[0usize].store(initial);
        raise_global_amax_bits(&amax, bits);
        amax[0usize].load()
    }

    #[cube(harness)]
    fn raise_prechecked_harness(initial: f32, value: f32) -> u32 {
        let amax = Shared::<[Atomic<u32>]>::new_slice(1usize);
        amax[0usize].store(u32::reinterpret(initial));
        raise_global_amax_prechecked(&amax, value);
        amax[0usize].load()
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

    #[test]
    fn finite_max_abs_returns_largest_finite_magnitude() {
        let mixed = [-4.25f32, f32::INFINITY, 2.5f32, f32::NAN];
        let got = finite_max_abs::harness::<TestRuntime, f32, Const<4>>(&mixed);
        assert_eq!(got, 4.25f32);
    }

    #[test]
    fn finite_max_abs_returns_zero_when_all_lanes_are_non_finite() {
        let non_finite = [f32::INFINITY, f32::NEG_INFINITY, f32::NAN, -0.0f32];
        let zero = finite_max_abs::harness::<TestRuntime, f32, Const<4>>(&non_finite);
        assert_eq!(zero, 0.0f32);
    }

    #[test]
    fn raise_global_amax_bits_ignores_zero_and_non_finite_bits() {
        let init = 2.0f32.to_bits();
        assert_eq!(raise_bits_harness::harness::<TestRuntime>(init, 0u32), init);
        assert_eq!(
            raise_bits_harness::harness::<TestRuntime>(init, f32::INFINITY.to_bits()),
            init
        );
        assert_eq!(
            raise_bits_harness::harness::<TestRuntime>(init, f32::NAN.to_bits()),
            init
        );
    }

    #[test]
    fn raise_global_amax_bits_raises_when_larger_than_current() {
        let init = 2.0f32.to_bits();
        let larger = 5.5f32.to_bits();
        assert_eq!(
            raise_bits_harness::harness::<TestRuntime>(init, larger),
            larger
        );
    }

    #[test]
    fn raise_global_amax_bits_preserves_current_when_smaller() {
        let init = 5.5f32.to_bits();
        let smaller = 1.25f32.to_bits();
        assert_eq!(
            raise_bits_harness::harness::<TestRuntime>(init, smaller),
            init
        );
    }

    #[test]
    fn raise_global_amax_prechecked_ignores_zero_and_non_finite_values() {
        let init = 2.0f32;
        assert_eq!(
            raise_prechecked_harness::harness::<TestRuntime>(init, 0.0f32),
            init.to_bits()
        );
        assert_eq!(
            raise_prechecked_harness::harness::<TestRuntime>(init, f32::INFINITY),
            init.to_bits()
        );
        assert_eq!(
            raise_prechecked_harness::harness::<TestRuntime>(init, f32::NAN),
            init.to_bits()
        );
    }

    #[test]
    fn raise_global_amax_prechecked_raises_when_larger_than_current() {
        let larger = 7.25f32;
        assert_eq!(
            raise_prechecked_harness::harness::<TestRuntime>(2.0f32, larger),
            larger.to_bits()
        );
    }

    #[test]
    fn raise_global_amax_prechecked_preserves_current_when_smaller() {
        let init = 7.25f32;
        assert_eq!(
            raise_prechecked_harness::harness::<TestRuntime>(init, 1.5f32),
            init.to_bits()
        );
    }
}
