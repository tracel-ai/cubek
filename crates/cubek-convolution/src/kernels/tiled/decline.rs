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
    /// A group of one input and one output channel, which the depthwise kernel serves.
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
    /// Packed spans whose operands are not a dense `[1, rows, channels]` input and output, a
    /// `[slots, columns, channels]` ring at the input's element and a `u32` table of four entries
    /// a sequence.
    SpanOperands,
    /// A ring shorter than the positions the taps read back.
    RingShorterThanPast,
    /// A span setting whose unit block leaves the ring's readers in more than one unit.
    SpanBlockRows,
    /// An epilogue whose bias is not a dense vector of the channels or whose gate is not of the
    /// output's shape and strides.
    EpilogueOperands,
    /// An epilogue on a convolution other than a dense causal per-channel forward over one spatial
    /// dim at stride 1, with a residual only where the output has the input's rows.
    EpilogueProblem,
    /// An epilogue on a routine that has none.
    EpilogueRoutine,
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
                "a group of one input and one output channel is a depthwise convolution, which has a kernel of its own"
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
                "the forward output's extent is (input + 2 padding - dilation (taps - 1) - 1) / stride + 1 along each spatial dimension"
            }
            Self::WeightGradExtent => {
                "the output gradient's extent is (input + 2 padding - dilation (weight gradient taps - 1) - 1) / stride + 1 along each spatial dimension"
            }
            Self::DataGradExtent => {
                "the output gradient's extent is (input gradient + 2 padding - dilation (taps - 1) - 1) / stride + 1 along each spatial dimension"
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
            Self::SpanOperands => {
                "packed spans take a dense [1, rows, channels] input and output, a [slots, columns, channels] ring and a u32 [sequences, 4] table"
            }
            Self::RingShorterThanPast => {
                "the ring holds at least the positions the taps read back"
            }
            Self::SpanBlockRows => {
                "a span setting's unit block holds every row that reads the ring"
            }
            Self::EpilogueOperands => {
                "an epilogue's bias is a dense vector of the channels and its gate has the output's shape and strides"
            }
            Self::EpilogueProblem => {
                "an epilogue follows a dense per-channel forward over one spatial dim at stride 1, its residual one whose output has the input's rows"
            }
            Self::EpilogueRoutine => "only the plane window routines apply an epilogue",
        }
    }
}

impl From<ConvDecline> for Decline {
    fn from(decline: ConvDecline) -> Self {
        Decline::Unserved { why: decline.why() }
    }
}
