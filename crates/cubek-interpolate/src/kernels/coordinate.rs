use crate::definition::Transform;
use cubecl::tile::{Dimension, layout::PhysicalAxisMap};
use cubek_std::operand::ResampleRational;

/// Reduces `transform` into a lowest-terms [`ResampleRational`] mapping output coordinates to
/// source coordinates as `(scale * out + offset) / divisor`.
pub fn rational_of(transform: Transform) -> ResampleRational {
    let offset_denominator = transform.offset_denominator;
    assert!(offset_denominator > 0, "a source coordinate runs forwards");
    let offset_denominator = offset_denominator as usize;
    let scale = transform.scale_numerator * offset_denominator;
    let offset = transform.offset_numerator * transform.scale_denominator as isize;
    let divisor = transform.scale_denominator * offset_denominator;
    let common = gcd(gcd(scale, divisor), offset.unsigned_abs());
    ResampleRational {
        scale: scale / common,
        offset: offset / common as isize,
        divisor: divisor / common,
    }
}

/// Maps a tap range whose zero is `radius` samples before `floor(coordinate)`.
///
/// When `scale` is 0 (for example, input extent of 1 under `align_corners`), the source coordinate
/// does not move with the output and the output term is omitted because [`PhysicalAxisMap`]
/// rejects zero coefficients.
pub fn tap_dimension(
    rational: ResampleRational,
    output: Dimension,
    tap: Dimension,
    radius: usize,
) -> PhysicalAxisMap {
    let moving = [(output, rational.scale), (tap, rational.divisor)];
    let terms: &[(Dimension, usize)] = match rational.scale == 0 {
        true => &moving[1..],
        false => &moving,
    };
    let offset = rational.offset - (radius * rational.divisor) as isize;
    PhysicalAxisMap::affine(terms)
        .shifted(offset)
        .over(rational.divisor)
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a.max(1) } else { gcd(b, a % b) }
}
