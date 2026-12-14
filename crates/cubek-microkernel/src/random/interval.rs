use cubecl::prelude::*;

/// The values of 24 bits, the precision of an `f32`.
const VALUES_OF_24_BITS: f32 = 16777216.0;

/// One more than the values of 23 bits, leaving room for the offset of one.
const VALUES_OF_23_BITS_AND_ONE: f32 = 8388609.0;

/// `int_random` in the unit interval `[0, 1)`, from its upper 24 bits: every value a multiple of
/// 2^-24, the precision of an `f32`.
/// <https://lemire.me/blog/2017/02/28/how-many-floating-point-numbers-are-in-the-interval-01/>
#[cube(harness)]
pub fn to_unit_interval_closed_open<N: Size>(int_random: Vector<u32, N>) -> Vector<f32, N> {
    let shifted = int_random >> Vector::new(8u32);
    Vector::cast_from(shifted) / Vector::new(VALUES_OF_24_BITS)
}

/// `int_random` in the unit interval `(0, 1)`, from its upper 23 bits.
#[cube(harness)]
pub fn to_unit_interval_open<N: Size>(int_random: Vector<u32, N>) -> Vector<f32, N> {
    let shifted = int_random >> Vector::new(9u32);
    (Vector::cast_from(shifted) + Vector::new(1.0f32)) / Vector::new(VALUES_OF_23_BITS_AND_ONE)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::TestRuntime;

    /// The smallest draw lands on zero and the largest just below one.
    #[test]
    fn closed_open_reaches_zero_and_stays_below_one() {
        let unit = to_unit_interval_closed_open::harness::<TestRuntime, Const<2>>(&[0, u32::MAX]);
        assert_eq!(unit[0], 0.0);
        assert!((0.999_999_9..1.0).contains(&unit[1]), "{unit:?}");
    }

    /// The smallest draw lands just above zero and the largest just below one.
    #[test]
    fn open_stays_inside_zero_and_one() {
        let unit = to_unit_interval_open::harness::<TestRuntime, Const<2>>(&[0, u32::MAX]);
        assert!(unit[0] > 0.0, "{unit:?}");
        assert!((0.999_999_9..1.0).contains(&unit[1]), "{unit:?}");
    }
}
