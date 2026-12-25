//! An integer small enough for the mantissa of an `f32`, taken out of one or left in one by a single
//! addition, where a conversion runs at a fraction of the rate on many devices.

use cubecl::{self as cubecl, cube, prelude::*};

/// `1.5 · 2^23`: the sum of it and a value below `2^22` in magnitude is that value rounded to an
/// integer, ties to the even one, whose two's complement the low bits of the sum hold.
pub const INTEGER_ORIGIN: f32 = 12_582_912.0;

/// The bits of [`INTEGER_ORIGIN`]: added to an integer below `2^22` in magnitude, they are the bits
/// of [`INTEGER_ORIGIN`] plus that integer.
pub const INTEGER_ORIGIN_BITS: i32 = 0x4B40_0000;

/// The integer `from_origin` holds past [`INTEGER_ORIGIN_BITS`], as a float.
///
/// # Assumptions
///
/// - The integer is below `2^22` in magnitude.
#[cube(harness)]
pub fn small_integer_to_float(from_origin: i32) -> f32 {
    f32::reinterpret(from_origin) - INTEGER_ORIGIN
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::TestRuntime;

    /// The integers at both ends of the range, the ones around zero, and a negative one with every
    /// low bit set come back as they are.
    #[test]
    fn an_integer_past_the_origin_is_itself_as_a_float() {
        let farthest = (1 << 22) - 1;
        for integer in [-farthest, -262_143, -1, 0, 1, 262_143, farthest] {
            let from_origin = INTEGER_ORIGIN_BITS + integer;
            let float = small_integer_to_float::harness::<TestRuntime>(from_origin);
            assert_eq!(float, integer as f32);
        }
    }
}
