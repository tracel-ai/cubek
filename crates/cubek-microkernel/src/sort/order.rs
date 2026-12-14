use cubecl::{self as cubecl, cube, prelude::*};

/// Whether `(a, a_index)` goes strictly before `(b, b_index)` in a sorted row: by key, ascending or
/// `descending`; a NaN after every number ascending and before every number descending; and where
/// the keys tie, NaN with NaN included, the lower index first in both directions.
///
/// Descending flips the key compare only, never the tie rule, so a row sorted either way holds
/// equal keys in the order they were read.
#[cube]
pub fn sorts_before<E: Numeric>(
    a: E,
    a_index: u32,
    b: E,
    b_index: u32,
    #[comptime] descending: bool,
) -> bool {
    let a_nan = is_nan::<E>(a);
    let b_nan = is_nan::<E>(b);
    let numbers = !a_nan && !b_nan;
    let (nan_ahead, key_ahead) = if descending {
        (a_nan && !b_nan, a > b)
    } else {
        (b_nan && !a_nan, a < b)
    };
    let tie = (numbers && a == b) || (a_nan && b_nan);
    nan_ahead || (numbers && key_ahead) || (tie && a_index < b_index)
}

/// Whether `value` is NaN, for any element: `cubecl`'s `is_nan` asks for a float type, and a
/// self-comparison is folded away under fast math.
#[cube]
fn is_nan<E: Numeric>(value: E) -> bool {
    let element = elem_type_of::<E>();
    let mut nan = false;
    if comptime!(element.is_float()) {
        nan = f32::cast_from(value).is_nan();
    }
    nan
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::TestRuntime;

    #[cube(harness)]
    fn ranks<E: Numeric>(
        a: E,
        a_index: u32,
        b: E,
        b_index: u32,
        #[comptime] descending: bool,
    ) -> bool {
        sorts_before::<E>(a, a_index, b, b_index, descending)
    }

    fn sorts<E: Numeric + CubeElement + LaunchArg>(
        a: E,
        ai: u32,
        b: E,
        bi: u32,
        descending: bool,
    ) -> bool {
        ranks::harness::<TestRuntime, E>(a, ai, b, bi, descending)
    }

    #[test]
    fn nan_sorts_last_ascending() {
        assert!(sorts(1.0, 0, f32::NAN, 1, false));
        assert!(!sorts(f32::NAN, 0, 1.0, 1, false));
    }

    #[test]
    fn nan_sorts_last_ascending_f16() {
        use cubecl::ir::{ElemType, FloatKind};
        use half::f16;
        let features = cubecl::test_device().client().properties().features.clone();
        if !features.supports_type(ElemType::Float(FloatKind::F16)) {
            eprintln!("skipped: the test device stores no f16");
            return;
        }
        let nan = f16::NAN;
        assert!(sorts(f16::ONE, 0, nan, 1, false));
        assert!(!sorts(nan, 0, f16::ONE, 1, false));
    }

    #[test]
    fn nan_sorts_first_descending() {
        assert!(sorts(f32::NAN, 1, 1.0, 0, true));
        assert!(!sorts(1.0, 0, f32::NAN, 1, true));
    }

    #[test]
    fn ties_go_to_the_lower_index() {
        for d in [false, true] {
            assert!(sorts(2.0, 0, 2.0, 1, d));
            assert!(!sorts(2.0, 1, 2.0, 0, d));
            assert!(sorts(f32::NAN, 0, f32::NAN, 1, d));
            assert!(!sorts(f32::NAN, 1, f32::NAN, 0, d));
        }
    }

    #[test]
    fn descending_flips_keys_only() {
        assert!(sorts(3.0, 5, 1.0, 0, true));
        assert!(sorts(4i32, 9, -7i32, 0, true));
    }
}
