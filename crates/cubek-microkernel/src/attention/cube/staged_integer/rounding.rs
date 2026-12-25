//! A row of values rounded to 8-bit integers, each block of it under a scale of its own: the block's
//! largest magnitude over 127.

use crate::small_integer::INTEGER_ORIGIN;
use cubecl::{self as cubecl, cube, prelude::*};

/// Values of a row one scale rounds.
pub const VALUES_PER_SCALE: usize = 32;

/// Values a word of codes packs.
pub const CODES_PER_WORD: usize = 4;

const LARGEST_CODE: f32 = 127.0;

/// The largest magnitude [`LARGEST_CODE`] divided by overflows: a block of none above it rounds to
/// zeros.
const LARGEST_LOST: f32 = LARGEST_CODE / f32::MAX;

const MAGNITUDE_BITS: u32 = 0x7FFF_FFFF;
const INFINITY_BITS: u32 = 0x7F80_0000;
const QUIET_NAN_BIT: u32 = 0x0040_0000;

const _: () = {
    let largest_dot = VALUES_PER_SCALE * (LARGEST_CODE * LARGEST_CODE) as usize;
    assert!(
        largest_dot < 1 << 22,
        "`small_integer_to_float` reads back a dot of two blocks of codes"
    );
};

/// How one block of a row is rounded, and what its codes are multiplied by to be read back.
#[derive(CubeType)]
pub struct BlockRounding {
    /// What its codes are multiplied by: NaN for a block that holds a NaN or an infinity, so that no
    /// score of its row passes for a number.
    pub scale: f32,
    /// What its values are multiplied by before they are rounded.
    pub inverse: f32,
}

#[cube]
impl BlockRounding {
    /// The rounding of a block whose largest magnitude has the bits `largest`
    /// ([`largest_magnitude_bits`]).
    pub fn of(largest: u32) -> BlockRounding {
        let magnitude = f32::reinterpret(largest);
        BlockRounding {
            scale: select(
                largest < INFINITY_BITS,
                magnitude / LARGEST_CODE,
                f32::reinterpret(largest | QUIET_NAN_BIT),
            ),
            inverse: select(magnitude > LARGEST_LOST, LARGEST_CODE / magnitude, 0.0),
        }
    }
}

/// The bits of the largest magnitude among `values` and the one `so_far` holds. As integers they
/// order as the magnitudes do, an infinity above every number and a NaN above it.
#[cube]
pub fn largest_magnitude_bits(so_far: u32, values: &Array<f32>, #[comptime] count: usize) -> u32 {
    let mut largest = so_far;
    #[unroll]
    for value in 0..count {
        largest = max(largest, u32::reinterpret(values[value]) & MAGNITUDE_BITS);
    }
    largest
}

/// The `word`-th run of [`CODES_PER_WORD`] of `values`, rounded by `rounding` and packed, the first
/// in the low byte.
#[cube]
pub fn rounded_word(values: &Array<f32>, #[comptime] word: usize, rounding: &BlockRounding) -> u32 {
    let mut packed = 0u32;
    #[unroll]
    for place in 0..CODES_PER_WORD {
        let value = values[comptime!(word * CODES_PER_WORD + place)];
        let code = u32::reinterpret(fma(value, rounding.inverse, INTEGER_ORIGIN)) & 0xFF;
        packed |= code << comptime!((place * 8) as u32);
    }
    packed
}
