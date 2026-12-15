use cubecl::tile::launch::Decline;

/// Why the tiled convolution declines a launch: operands, arguments or extents that do not state
/// one convolution it computes, or a setting the device cannot serve.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConvDecline {
    /// A bias that is not one value for each output channel, as a vector of that length.
    BiasShape,
    /// A bias of another element than the output's.
    BiasElement,
    /// An output of an element that is not a float, which the bias and the sum are added in.
    OutputElement,
    /// Input channels that are not a whole number of groups of the weight's input channels, or
    /// filters that the same number of groups does not divide.
    Groups,
    /// A group of one input and one output channel, whose channels the operation, the bias or the
    /// routine would have to contract or read along.
    Depthwise,
    /// A convolution over no spatial dim.
    NoSpatialDim,
    /// A convolution over more spatial dims than the dimension labels number.
    TooManySpatialDims,
    /// Operands whose rank is not two more than the arguments' spatial dims: channels last
    /// activations and a `[co, taps.., ci]` weight or weight gradient.
    RankMismatch,
    /// An operand that is quantized, whose scales the binding would drop.
    Quantized,
    /// The gradient of the input at a stride above 1 along a dim with a dilation above 1: the
    /// phases of the stride would leave input cells that no phase writes.
    DataBackwardStridedDilated,
    /// An output of other channels than the weight's filters, or that do not split into the groups.
    OutChannels,
    /// Operands of different batches.
    Batch,
    /// A weight with no taps along a dimension.
    KernelEmpty,
    /// A stride or a dilation of zero, which no window steps by.
    WindowStepZero,
    /// An output that holds elements over a contraction of none: no input channels, or an empty
    /// batch or output gradient under a weight gradient.
    ContractionEmpty,
    /// A forward output whose spatial extent is not the one the input, the taps and the window
    /// yield.
    ForwardExtent,
    /// An output gradient whose extent, with the input, the weight gradient's taps and the
    /// window, does not state one convolution.
    WeightGradExtent,
    /// An input gradient whose extent, with the taps and the window, does not yield the output
    /// gradient's.
    DataGradExtent,
    /// A tiled tensor whose dims the view reorders or whose channels it splits by group, since the
    /// tiling labels the buffer's dims.
    PermutedTiled,
    /// A transposed forward, which the tiled convolution states as no operation of its own.
    Transposed,
    /// A device that offers no instruction of the setting's kind for the problem's elements.
    InstructionUnoffered,
    /// A device whose instruction of the setting's kind the tile does not pick for the problem
    /// at the rows the setting names.
    RowsNotPicked,
    /// A setting that asks for a warpgroup MMA, whose stages only the TMA engine lands and which
    /// this convolution's fill never does.
    WgmmaUnserved,
    /// A flattened batch and output positions in a transposed forward or a phased data backward,
    /// or over one spatial dim.
    Unflattenable,
    /// A setting that flattens the batch and the output positions where the problem does not, or
    /// the reverse.
    FlattenElsewhere,
    /// A setting that spreads planes across a dimension the problem does not have: a forward
    /// that flattens its batch into the rows and has no groups.
    NothingAcross,
    /// A setting whose stages are not cut into tiles of the instruction.
    StageNotInTiles,
    /// A span convolution whose weight is not one filter of one input channel for each channel.
    SpanChannels,
    /// A span convolution over an input of more than one batch of packed rows.
    SpanInputBatch,
    /// A ring that is not `[slots, columns, channels]` of the convolution's channels.
    SpanRingShape,
    /// A ring of fewer columns than the taps reach into the past.
    SpanRingShorterThanPast,
    /// Taps that reach further into the past than the rows of a cube's box, which alone read the
    /// ring before it advances.
    SpanBlockRows,
    /// A span table that is not `[sequences, 4]`.
    SpanTableShape,
    /// Tap offsets that are not `[rows, groups, taps]`, the groups dividing the channels.
    SpanOffsetsShape,
    /// A span convolution holding more buffers than the device binds to one launch.
    SpanBindings,
    /// A span convolution over a tiled tensor, whose runs no strides place.
    SpanTiled,
    /// Stated extents whose window or operand size overflows.
    ExtentOverflow,
}

impl ConvDecline {
    const fn why(self) -> &'static str {
        match self {
            Self::BiasShape => {
                "the tiled forward convolution's bias is a vector of its output channels"
            }
            Self::BiasElement => "the tiled forward convolution's bias is of the output's element",
            Self::OutputElement => "the tiled convolution's output is a float",
            Self::Groups => {
                "the tiled convolution's input channels are a whole number of groups of the weight's input channels, and its filters split into that same number of groups"
            }
            Self::Depthwise => {
                "a group of one input and one output channel is a depthwise convolution, which has no channels to contract and none for a bias to read along"
            }
            Self::NoSpatialDim => "the tiled convolution has at least one spatial dimension",
            Self::TooManySpatialDims => {
                "the tiled convolution labels each dimension in a byte, which bounds how many spatial dimensions it has"
            }
            Self::RankMismatch => {
                "the tiled convolution reads channels last tensors and a [co, taps.., ci] weight, one dim per spatial dimension of its arguments"
            }
            Self::Quantized => {
                "the tiled convolution reads float operands, a quantized one would lose its scales"
            }
            Self::DataBackwardStridedDilated => {
                "the tiled data backward convolution has a dilation of 1 along a strided dimension, whose phases would leave input cells unwritten"
            }
            Self::OutChannels => "the tiled convolution's output channels are its weight's filters",
            Self::Batch => "the tiled convolution's operands share one batch",
            Self::KernelEmpty => {
                "the tiled convolution's weight has at least one tap along each spatial dimension"
            }
            Self::WindowStepZero => {
                "the tiled convolution's stride and dilation are at least 1 along each spatial dimension"
            }
            Self::ContractionEmpty => {
                "the tiled convolution contracts at least one cell for each element it writes, a sum of nothing is not stored"
            }
            Self::ForwardExtent => {
                "the forward output's extent is (input + padding + end padding - dilation (taps - 1) - 1) / stride + 1 along each spatial dimension, the end padding the padding or, omitted, none"
            }
            Self::WeightGradExtent => {
                "the output gradient's extent is (input + padding + end padding - dilation (weight gradient taps - 1) - 1) / stride + 1 along each spatial dimension, the end padding the padding or, omitted, none"
            }
            Self::DataGradExtent => {
                "the output gradient's extent is (input gradient + padding + end padding - dilation (taps - 1) - 1) / stride + 1 along each spatial dimension, the end padding the padding or, omitted, none"
            }
            Self::PermutedTiled => {
                "the tiled convolution cannot reorder a tiled tensor's dims or split its channels by group"
            }
            Self::Transposed => {
                "the tiled convolution has no transposed forward, which is its data backward at a stride"
            }
            Self::InstructionUnoffered => {
                "the device offers no instruction of this kind for the problem's elements"
            }
            Self::RowsNotPicked => {
                "the tile picks an instruction of other rows than the setting's for this problem"
            }
            Self::WgmmaUnserved => "a warpgroup MMA reads its stages as the TMA engine lands them",
            Self::Unflattenable => {
                "the tiled convolution flattens the batch and the output positions of a forward, a weight backward or an unphased data backward of two spatial dims or more"
            }
            Self::FlattenElsewhere => {
                "the setting flattens the batch and the output positions where the problem does not, or the reverse"
            }
            Self::NothingAcross => {
                "the setting spreads planes across a dimension the problem does not have"
            }
            Self::StageNotInTiles => {
                "the tiled convolution's stages lie in tiles of the instruction"
            }
            Self::SpanChannels => {
                "the span convolution's weight holds one filter of one input channel for each channel"
            }
            Self::SpanInputBatch => "the span convolution's input is one batch of packed rows",
            Self::SpanRingShape => {
                "the span convolution's ring is [slots, columns, channels] of its channels"
            }
            Self::SpanRingShorterThanPast => {
                "the span convolution's ring holds at least the columns its taps reach into the past"
            }
            Self::SpanBlockRows => {
                "the span convolution's taps reach no further into the past than the rows of a cube's box"
            }
            Self::SpanTableShape => "the span convolution's table is [sequences, 4]",
            Self::SpanOffsetsShape => {
                "the span convolution's tap offsets are [rows, groups, taps], its groups dividing the channels"
            }
            Self::SpanBindings => {
                "the span convolution binds no more buffers than the device binds to one launch"
            }
            Self::SpanTiled => "the span convolution reads and writes tensors placed by strides",
            Self::ExtentOverflow => "the tiled convolution's windows and operand sizes fit a usize",
        }
    }
}

impl From<ConvDecline> for Decline {
    fn from(decline: ConvDecline) -> Self {
        Decline::Unserved { why: decline.why() }
    }
}
