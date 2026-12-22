use crate::components::ConvolutionOperation;
use cubecl::prelude::TensorBinding;
use cubecl::tile::Dimension;
use cubecl::tile::layout::{PhysicalAxisMap, Scale};
use cubek_std::InputBinding;
use serde::{Deserialize, Serialize};

/// Spatial convolution arguments (stride / beginning padding / dilation per spatial dim).
///
/// The tiled routines pad the end as the beginning, and decline an output of another extent: a
/// window that pads its ends apart is a [`SpatialWindow`]. The other kernels read the end padding
/// from the output's extent.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(into = "ArgsRepr", try_from = "ArgsRepr")]
pub struct ConvolutionArgs<const N_SPATIAL: usize> {
    pub stride: [usize; N_SPATIAL],
    /// Padding at the beginning of each spatial dimension.
    pub padding: [usize; N_SPATIAL],
    pub dilation: [usize; N_SPATIAL],
}

impl<const N_SPATIAL: usize> ConvolutionArgs<N_SPATIAL> {
    /// The window of each spatial dimension.
    pub fn windows(&self) -> [SpatialWindow; N_SPATIAL] {
        std::array::from_fn(|dim| SpatialWindow {
            stride: self.stride[dim],
            padding: self.padding[dim],
            dilation: self.dilation[dim],
            padding_end: self.padding[dim] as isize,
        })
    }
}

/// The serialized form of [`ConvolutionArgs`], whose arrays serde has no impl for at any length.
#[derive(Debug, Serialize, Deserialize)]
struct ArgsRepr {
    stride: Vec<usize>,
    padding: Vec<usize>,
    dilation: Vec<usize>,
}

impl<const N_SPATIAL: usize> From<ConvolutionArgs<N_SPATIAL>> for ArgsRepr {
    fn from(args: ConvolutionArgs<N_SPATIAL>) -> Self {
        Self {
            stride: args.stride.to_vec(),
            padding: args.padding.to_vec(),
            dilation: args.dilation.to_vec(),
        }
    }
}

impl<const N_SPATIAL: usize> TryFrom<ArgsRepr> for ConvolutionArgs<N_SPATIAL> {
    type Error = String;

    fn try_from(repr: ArgsRepr) -> Result<Self, String> {
        let dims = |dims: Vec<usize>| {
            <[usize; N_SPATIAL]>::try_from(dims)
                .map_err(|dims| format!("{} spatial dims, not {N_SPATIAL}", dims.len()))
        };
        Ok(Self {
            stride: dims(repr.stride)?,
            padding: dims(repr.padding)?,
            dilation: dims(repr.dilation)?,
        })
    }
}

/// The stride, padding before and after, and dilation of one spatial dimension.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(into = "WindowRepr", from = "WindowRepr")]
pub struct SpatialWindow {
    pub stride: usize,
    /// The padding before the input's first position.
    pub padding: usize,
    pub dilation: usize,
    /// The padding after the input's last position, negative where the window stops that many
    /// positions short of the input's end.
    pub padding_end: isize,
}

/// Prints the end padding only where it differs, since a tune key's text carries it into the logs.
impl core::fmt::Debug for SpatialWindow {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let mut window = f.debug_struct("SpatialWindow");
        window
            .field("stride", &self.stride)
            .field("padding", &self.padding)
            .field("dilation", &self.dilation);
        if let Some(end) = self.uneven_end() {
            window.field("padding_end", &end);
        }
        window.finish()
    }
}

/// The serialized form of [`SpatialWindow`], without an end padding that is the beginning's. A field
/// it does not know is refused, since skipping one would load another window.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct WindowRepr {
    pub stride: usize,
    pub padding: usize,
    pub dilation: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub padding_end: Option<isize>,
}

impl From<SpatialWindow> for WindowRepr {
    fn from(window: SpatialWindow) -> Self {
        Self {
            stride: window.stride,
            padding: window.padding,
            dilation: window.dilation,
            padding_end: window.uneven_end(),
        }
    }
}

impl From<WindowRepr> for SpatialWindow {
    fn from(repr: WindowRepr) -> Self {
        Self {
            stride: repr.stride,
            padding: repr.padding,
            dilation: repr.dilation,
            padding_end: repr.padding_end.unwrap_or(repr.padding as isize),
        }
    }
}

/// The length of a spatial dim.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpatialExtent(pub usize);

/// How many taps a window has along a spatial dim.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TapCount(pub usize);

/// A position along a spatial dim.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpatialPosition(pub usize);

/// The index of a tap along a spatial dim.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TapIndex(pub usize);

impl SpatialWindow {
    /// The extent a window of `kernel` taps yields over an `input` of that extent, zero where the
    /// dilated taps do not fit the padded input.
    ///
    /// # Assumptions
    ///
    /// The stride is at least 1.
    pub fn output(&self, input: SpatialExtent, kernel: TapCount) -> usize {
        let padded = (input.0 + self.padding).saturating_add_signed(self.padding_end);
        let span = self.dilation * kernel.0.saturating_sub(1) + 1;
        match padded.checked_sub(span) {
            Some(room) => room / self.stride + 1,
            None => 0,
        }
    }

    /// The input position a forward window reads at output position `out` and tap `tap`,
    /// `out * stride + tap * dilation - padding`: negative before the input's start.
    pub fn position(&self, out: SpatialPosition, tap: TapIndex) -> isize {
        (out.0 * self.stride + tap.0 * self.dilation) as isize - self.padding as isize
    }

    /// The gradient position the data backward reads at input position `pos` and tap `tap`,
    /// `pos + padding - tap * dilation`, at stride 1: negative before the gradient's start.
    pub fn gradient_position(&self, pos: SpatialPosition, tap: TapIndex) -> isize {
        (pos.0 + self.padding) as isize - (tap.0 * self.dilation) as isize
    }

    /// [`Self::position`] as a map over the dimensions `out` and `tap`, for a tile projection.
    pub fn position_map(&self, out: Dimension, tap: Dimension) -> PhysicalAxisMap {
        PhysicalAxisMap::affine(&[(out, self.stride), (tap, self.dilation)])
            .shifted(-(self.padding as isize))
    }

    /// [`Self::gradient_position`] as a map over the dimensions `pos` and `tap`.
    pub fn gradient_position_map(&self, pos: Dimension, tap: Dimension) -> PhysicalAxisMap {
        PhysicalAxisMap::scaled(&[
            (pos, Scale::Static(1)),
            (tap, Scale::Static(-(self.dilation as isize))),
        ])
        .shifted(self.padding as isize)
    }
}

impl SpatialWindow {
    /// The end padding where it is not the beginning's: most windows pad both ends alike, and a
    /// tune key states only what differs.
    fn uneven_end(&self) -> Option<isize> {
        (self.padding_end != self.padding as isize).then_some(self.padding_end)
    }
}

#[allow(clippy::large_enum_variant)]
/// Per-operation tensor bindings supplied to `launch_ref`.
///
/// Each variant carries exactly the bindings the corresponding operation needs.
/// The discriminant maps 1:1 to `ConvolutionOperation`.
pub enum ConvolutionInputs {
    Forward {
        input: InputBinding,
        weight: InputBinding,
        bias: Option<InputBinding>,
        out: TensorBinding,
    },
    BackwardData {
        out_grad: InputBinding,
        weights: InputBinding,
        in_grad: TensorBinding,
    },
    BackwardWeight {
        input: InputBinding,
        out_grad: InputBinding,
        weight_grad: TensorBinding,
    },
}

impl ConvolutionInputs {
    pub fn operation(&self) -> ConvolutionOperation {
        match self {
            ConvolutionInputs::Forward { .. } => ConvolutionOperation::Forward,
            ConvolutionInputs::BackwardData { .. } => ConvolutionOperation::BackwardData,
            ConvolutionInputs::BackwardWeight { .. } => ConvolutionOperation::BackwardWeight,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn causal(stride: usize, dilation: usize, taps: usize) -> SpatialWindow {
        SpatialWindow {
            stride,
            padding: (taps - 1) * dilation,
            dilation,
            padding_end: 0,
        }
    }

    #[test]
    fn a_causal_window_yields_an_output_of_the_input_s_extent() {
        let window = causal(1, 2, 3);
        assert_eq!(window.output(SpatialExtent(7), TapCount(3)), 7);
    }

    #[test]
    fn a_strided_causal_window_yields_the_positions_it_steps_on() {
        let window = causal(2, 1, 3);
        assert_eq!(window.output(SpatialExtent(7), TapCount(3)), 4);
    }

    #[test]
    fn a_negative_end_padding_leaves_the_last_positions_unread() {
        let window = SpatialWindow {
            stride: 1,
            padding: 0,
            dilation: 1,
            padding_end: -1,
        };
        assert_eq!(window.output(SpatialExtent(8), TapCount(2)), 6);
    }

    #[test]
    fn a_window_that_leaves_every_position_unread_yields_nothing() {
        let window = SpatialWindow {
            stride: 1,
            padding: 0,
            dilation: 1,
            padding_end: -9,
        };
        assert_eq!(window.output(SpatialExtent(8), TapCount(1)), 0);
    }

    #[test]
    fn a_stored_window_loads_with_the_end_padding_it_had() {
        for padding_end in [-3, 0, 1, 2] {
            let window = SpatialWindow {
                stride: 2,
                padding: 1,
                dilation: 1,
                padding_end,
            };
            let stored = WindowRepr::from(window);
            assert_eq!(SpatialWindow::from(stored), window);
        }
    }
}
