//! Coordinate dimensions and gathered-window projection for 2-D NHWC pooling.

use cubecl::tile::{Dimension, Projection, layout::PhysicalAxisMap};

pub const BATCH: Dimension = Dimension(0);
pub const OUTPUT_H: Dimension = Dimension(1);
pub const OUTPUT_W: Dimension = Dimension(2);
pub const TAP_H: Dimension = Dimension(3);
pub const TAP_W: Dimension = Dimension(4);
pub const CHANNEL: Dimension = Dimension(5);

/// How a window of one pooled dimension lands on the input: output position `o` and tap `t` read
/// input position `o · stride + t · dilation - padding`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WindowDimension {
    pub taps: usize,
    pub stride: usize,
    pub dilation: usize,
    pub padding: usize,
}

impl WindowDimension {
    /// The input dimension this window reads, as the gather maps it from `output` and `tap`.
    pub fn input_dimension(&self, output: Dimension, tap: Dimension) -> PhysicalAxisMap {
        PhysicalAxisMap::affine(&[(output, self.stride), (tap, self.dilation)])
            .shifted(-(self.padding as isize))
    }

    /// Whether every tap of `outputs` positions reads inside an input `input` long.
    pub fn in_bounds(&self, outputs: usize, input: usize) -> bool {
        let last = outputs.saturating_sub(1) * self.stride + (self.taps - 1) * self.dilation;
        self.padding == 0 && last < input
    }
}

/// The NHWC input as every output position's window reads it.
pub fn input_projection(rows: WindowDimension, cols: WindowDimension) -> Projection {
    Projection::new(
        &[BATCH, OUTPUT_H, OUTPUT_W, TAP_H, TAP_W, CHANNEL],
        &[
            PhysicalAxisMap::of(BATCH),
            rows.input_dimension(OUTPUT_H, TAP_H),
            cols.input_dimension(OUTPUT_W, TAP_W),
            PhysicalAxisMap::of(CHANNEL),
        ],
    )
}
