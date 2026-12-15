use crate::components::ConvolutionOperation;
use cubecl::prelude::TensorBinding;
use cubecl::tile::Dimension;
use cubecl::tile::layout::{PhysicalAxisMap, Scale};
use cubek_std::InputBinding;
use serde::{Deserialize, Serialize};

/// Spatial convolution arguments (stride / beginning padding / dilation per spatial dim).
///
/// End padding is represented by the spatial extent of the output binding.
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
            end: EndPadding::AsBeginning,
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
pub struct SpatialWindow {
    pub stride: usize,
    /// The padding before the input's first position.
    pub padding: usize,
    pub dilation: usize,
    /// The padding after the input's last position.
    #[serde(default, skip_serializing_if = "EndPadding::is_as_beginning")]
    pub end: EndPadding,
}

/// Prints `end` only where it differs, since a tune key's text carries it into the logs.
impl core::fmt::Debug for SpatialWindow {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let mut window = f.debug_struct("SpatialWindow");
        window
            .field("stride", &self.stride)
            .field("padding", &self.padding)
            .field("dilation", &self.dilation);
        if !self.end.is_as_beginning() {
            window.field("end", &self.end);
        }
        window.finish()
    }
}

/// How a window pads past its input's end.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EndPadding {
    /// As many positions as before its start.
    #[default]
    AsBeginning,
    /// None: with a padding of `(taps - 1) * dilation` at stride 1, a causal convolution.
    Omitted,
}

impl EndPadding {
    fn is_as_beginning(&self) -> bool {
        *self == Self::AsBeginning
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
    /// The stride is at least 1, and the padded input and the dilated taps' span fit a `usize`.
    ///
    /// # Panics
    ///
    /// Where the padded input or the taps' span overflows.
    pub fn output(&self, input: SpatialExtent, kernel: TapCount) -> usize {
        self.checked_output(input, kernel)
            .expect("the padded input and the dilated taps' span fit a usize")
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

impl SpatialWindow {
    /// [`output`](Self::output), `None` where the padded input or the taps' span overflows.
    pub(crate) fn checked_output(&self, input: SpatialExtent, kernel: TapCount) -> Option<usize> {
        let end = match self.end {
            EndPadding::AsBeginning => self.padding,
            EndPadding::Omitted => 0,
        };
        let padded = input.0.checked_add(self.padding)?.checked_add(end)?;
        let span = self.dilation.checked_mul(kernel.0.saturating_sub(1))?;
        let span = span.checked_add(1)?;
        Some(match padded.checked_sub(span) {
            Some(room) => room / self.stride + 1,
            None => 0,
        })
    }

    /// This window with its end padding stated one way: omitting none is mirroring none, and
    /// one convolution takes one tune key.
    pub(crate) fn canonical(self) -> Self {
        match self.padding {
            0 => Self {
                end: EndPadding::AsBeginning,
                ..self
            },
            _ => self,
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
            end: EndPadding::Omitted,
        }
    }

    #[test]
    fn a_causal_window_yields_an_output_of_the_input_s_extent() {
        let window = causal(1, 2, 3);
        assert_eq!(window.output(SpatialExtent(7), TapCount(3)), 7);
    }

    #[test]
    fn omitting_no_padding_states_the_same_window() {
        let unpadded = causal(1, 1, 1);
        assert_eq!(unpadded.canonical().end, EndPadding::AsBeginning);
    }

    #[test]
    fn a_strided_causal_window_yields_the_positions_it_steps_on() {
        let window = causal(2, 1, 3);
        assert_eq!(window.output(SpatialExtent(7), TapCount(3)), 4);
    }
}
