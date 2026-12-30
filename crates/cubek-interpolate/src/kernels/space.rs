//! Coordinate dimensions and gathered-window projection for 2-D NHWC interpolation.

use super::coordinate::tap_dimension;
use cubecl::tile::{Dimension, Projection, layout::PhysicalAxisMap};
use cubek_std::operand::ResampleRational;

pub const BATCH: Dimension = Dimension(0);
pub const OUTPUT_H: Dimension = Dimension(1);
pub const OUTPUT_W: Dimension = Dimension(2);
pub const TAP_H: Dimension = Dimension(3);
pub const TAP_W: Dimension = Dimension(4);
pub const CHANNEL: Dimension = Dimension(5);

/// The NHWC input gathered over every output position's vertical and horizontal taps.
pub fn input_projection(row: ResampleRational, col: ResampleRational, radius: usize) -> Projection {
    Projection::new(
        &[BATCH, OUTPUT_H, OUTPUT_W, TAP_H, TAP_W, CHANNEL],
        &[
            PhysicalAxisMap::of(BATCH),
            tap_dimension(row, OUTPUT_H, TAP_H, radius),
            tap_dimension(col, OUTPUT_W, TAP_W, radius),
            PhysicalAxisMap::of(CHANNEL),
        ],
    )
}
