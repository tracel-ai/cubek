use crate::components::ConvolutionOperation;
use crate::kernels::tiled::{ConvDecline, G};
use cubecl::tile::Dimension;
use cubek_microkernel::matmul::{MatmulOperand, MatmulOperands};

/// Whether the channels are split into groups, each a convolution of its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConvGrouping {
    Whole,
    /// More than one group of more than one input or output channel, as many as the count holds.
    Grouped(usize),
    /// One input and one output channel a group: [`G`] is then the channel dimension of every
    /// operand rather than a dimension ahead of the free ones.
    Depthwise,
}

impl ConvGrouping {
    /// The grouping of a convolution of `group_count` groups, where none is as good as one: a count of
    /// zero never comes from [`ConvChannelOperands::grouping`], which declines the operands that
    /// state one.
    pub fn from_group_count(group_count: usize) -> Self {
        match group_count {
            0 | 1 => Self::Whole,
            _ => Self::Grouped(group_count),
        }
    }

    /// The grouping of a forward of `group_count` groups of `in_channel_count` input and
    /// `out_channel_count` output channels each.
    pub fn of_counts(
        group_count: usize,
        in_channel_count: usize,
        out_channel_count: usize,
    ) -> Self {
        match (group_count, in_channel_count, out_channel_count) {
            (groups, 1, 1) if groups > 1 => Self::Depthwise,
            _ => Self::from_group_count(group_count),
        }
    }

    /// Whether every group holds one input and one output channel.
    pub fn is_depthwise(self) -> bool {
        self == Self::Depthwise
    }

    /// The dimensions this grouping adds ahead of the free ones: the group, where the groups are
    /// not the channels themselves.
    pub fn dimensions(self) -> &'static [Dimension] {
        match self {
            Self::Whole | Self::Depthwise => &[],
            Self::Grouped(_) => &[G],
        }
    }

    /// How many dimensions this grouping adds: none, or the group.
    pub fn dimension_count(self) -> usize {
        self.dimensions().len()
    }
}

/// How a forward of one channel runs: one group of one input and one output channel, whose counts
/// state an ungrouped contraction as much as a per channel one.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum LoneChannelKind {
    /// A contraction over the one input channel.
    #[default]
    Contracted,
    /// Depthwise, its channel a dimension of every operand, as the span convolution runs it.
    PerChannel,
}

impl LoneChannelKind {
    /// How a forward runs whose roles are of `grouping` over `group_count` groups.
    pub fn held_by(grouping: ConvGrouping, group_count: usize) -> Self {
        match (grouping, group_count) {
            (ConvGrouping::Depthwise, 1) => Self::PerChannel,
            _ => Self::Contracted,
        }
    }

    /// The grouping of a forward of these counts ([`ConvGrouping::of_counts`]).
    pub fn grouping_of_counts(
        self,
        group_count: usize,
        in_channel_count: usize,
        out_channel_count: usize,
    ) -> ConvGrouping {
        match (self, group_count, in_channel_count, out_channel_count) {
            (Self::PerChannel, 1, 1, 1) => ConvGrouping::Depthwise,
            _ => ConvGrouping::of_counts(group_count, in_channel_count, out_channel_count),
        }
    }
}

/// Where a tensor's channel axis is, the one a split by group cuts in two.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChannelAxis {
    /// A weight's filters, or a bias.
    First,
    /// An activation's channels.
    Last,
}

impl ChannelAxis {
    /// The `shape` and `strides` of a tensor whose channels on this axis are cut into
    /// `[group_count, channels / group_count]`.
    ///
    /// # Assumptions
    ///
    /// The tensor has the axis, and the groups divide it.
    pub fn split(
        self,
        shape: &[usize],
        strides: &[usize],
        group_count: usize,
    ) -> (Vec<usize>, Vec<usize>) {
        let axis = match self {
            Self::First => 0,
            Self::Last => shape.len() - 1,
        };
        let (extent, stride) = (shape[axis], strides[axis]);
        let per_group = extent / group_count;
        let (mut shape, mut strides) = (shape.to_vec(), strides.to_vec());
        shape.splice(axis..=axis, [group_count, per_group]);
        strides.splice(axis..=axis, [stride * per_group, stride]);
        (shape, strides)
    }
}

/// Which operand of an operation holds the input channels, which the output channels and which is
/// the weight (or its gradient): where the group count is read from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConvChannelOperands {
    /// The activation whose channels are the input's.
    pub input: MatmulOperand,
    /// The activation whose channels are the output's.
    pub output: MatmulOperand,
    /// The weight or its gradient, whose first dim is the filters and whose last is the input
    /// channels of one group.
    pub weight: MatmulOperand,
}

/// The channel counts a group count is read from.
struct GroupChannels {
    pub input_count: usize,
    pub output_count: usize,
    pub filter_count: usize,
    pub per_group_count: usize,
}

/// What the channel counts of a convolution state about its groups, the cases in the order they
/// are told apart.
#[derive(Debug, PartialEq, Eq)]
enum GroupSplit {
    /// No input channels and none per group: nothing to split.
    Empty,
    /// Input channels that are none, or not a whole number of the weight's, or a weight of none.
    Indivisible,
    /// Filters that the groups do not divide.
    FiltersIndivisible,
    /// Output channels that the groups do not divide.
    OutputIndivisible,
    /// Groups of one input and one output channel each.
    Depthwise,
    /// This many groups, one or more.
    Grouped(usize),
}

impl GroupSplit {
    fn of(channels: &GroupChannels) -> Self {
        let GroupChannels {
            input_count,
            output_count,
            filter_count,
            per_group_count,
        } = *channels;
        if per_group_count == 0 && input_count == 0 {
            return Self::Empty;
        }
        if per_group_count == 0 || input_count == 0 || input_count % per_group_count != 0 {
            return Self::Indivisible;
        }
        let groups = input_count / per_group_count;
        if filter_count % groups != 0 {
            return Self::FiltersIndivisible;
        }
        if output_count % groups != 0 {
            return Self::OutputIndivisible;
        }
        if groups > 1 && per_group_count == 1 && filter_count == groups && output_count == groups {
            return Self::Depthwise;
        }
        Self::Grouped(groups)
    }
}

impl ConvChannelOperands {
    /// Where `operation` keeps its channels.
    ///
    /// # Errors
    ///
    /// [`ConvDecline::Transposed`], for a transposed forward.
    pub fn of(operation: ConvolutionOperation) -> Result<Self, ConvDecline> {
        use MatmulOperand::{Lhs, Out, Rhs};
        match operation {
            ConvolutionOperation::Forward => Ok(Self {
                input: Lhs,
                output: Out,
                weight: Rhs,
            }),
            ConvolutionOperation::BackwardWeight => Ok(Self {
                input: Lhs,
                output: Rhs,
                weight: Out,
            }),
            ConvolutionOperation::BackwardData => Ok(Self {
                input: Out,
                output: Lhs,
                weight: Rhs,
            }),
            ConvolutionOperation::ForwardTransposed => Err(ConvDecline::Transposed),
        }
    }

    /// Where `operand`'s channel axis is.
    pub fn axis(&self, operand: MatmulOperand) -> ChannelAxis {
        match operand == self.weight {
            true => ChannelAxis::First,
            false => ChannelAxis::Last,
        }
    }

    /// The grouping `shapes`, the operands in their own layouts, state: the input channels over
    /// the weight's channels per group.
    ///
    /// # Assumptions
    ///
    /// Every shape of `shapes` has at least one dim.
    ///
    /// # Errors
    ///
    /// [`ConvDecline::Groups`], where the input channels or the weight's filters are not whole
    /// groups of the weight's input channels. [`ConvDecline::OutChannels`], where the output's
    /// channels do not split into those groups.
    ///
    /// # Panics
    ///
    /// On a shape with no dim, against the assumption.
    pub fn grouping(&self, shapes: &MatmulOperands<&[usize]>) -> Result<ConvGrouping, ConvDecline> {
        let counts = self.counts(shapes);
        match GroupSplit::of(&counts) {
            GroupSplit::Empty => Ok(ConvGrouping::Whole),
            GroupSplit::Indivisible | GroupSplit::FiltersIndivisible => Err(ConvDecline::Groups),
            GroupSplit::OutputIndivisible => Err(ConvDecline::OutChannels),
            GroupSplit::Depthwise => Ok(ConvGrouping::Depthwise),
            GroupSplit::Grouped(groups) => Ok(ConvGrouping::from_group_count(groups)),
        }
    }

    /// [`grouping`](Self::grouping) of a forward's `shapes`, a lone channel run as `lone_channel`
    /// says.
    ///
    /// # Assumptions
    ///
    /// As [`grouping`](Self::grouping).
    ///
    /// # Errors
    ///
    /// As [`grouping`](Self::grouping).
    pub fn grouping_with(
        &self,
        lone_channel: LoneChannelKind,
        shapes: &MatmulOperands<&[usize]>,
    ) -> Result<ConvGrouping, ConvDecline> {
        let grouping = self.grouping(shapes)?;
        let lone = matches!(
            self.counts(shapes),
            GroupChannels {
                input_count: 1,
                output_count: 1,
                filter_count: 1,
                per_group_count: 1,
            }
        );
        Ok(match (lone_channel, lone) {
            (LoneChannelKind::PerChannel, true) => ConvGrouping::Depthwise,
            _ => grouping,
        })
    }
}

impl ConvChannelOperands {
    /// The channel counts `shapes` state.
    fn counts(&self, shapes: &MatmulOperands<&[usize]>) -> GroupChannels {
        let channels = |operand| {
            shapes
                .get_ref(operand)
                .last()
                .copied()
                .expect("an operand has a channels dim")
        };
        GroupChannels {
            input_count: channels(self.input),
            output_count: channels(self.output),
            filter_count: shapes.get_ref(self.weight)[0],
            per_group_count: channels(self.weight),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ConvolutionOperation::{BackwardWeight, Forward};

    fn counts(
        input_count: usize,
        output_count: usize,
        filter_count: usize,
        per_group_count: usize,
    ) -> GroupChannels {
        GroupChannels {
            input_count,
            output_count,
            filter_count,
            per_group_count,
        }
    }

    #[test]
    fn group_split_tells_each_case_apart() {
        let cases = [
            (counts(0, 8, 8, 0), GroupSplit::Empty),
            (counts(0, 8, 8, 4), GroupSplit::Indivisible),
            (counts(8, 8, 8, 0), GroupSplit::Indivisible),
            (counts(10, 8, 8, 4), GroupSplit::Indivisible),
            (counts(8, 8, 9, 4), GroupSplit::FiltersIndivisible),
            (counts(8, 9, 8, 4), GroupSplit::OutputIndivisible),
            (counts(8, 8, 8, 1), GroupSplit::Depthwise),
            (counts(8, 16, 16, 1), GroupSplit::Grouped(8)),
            (counts(8, 16, 8, 1), GroupSplit::Grouped(8)),
            (counts(8, 8, 8, 8), GroupSplit::Grouped(1)),
            (counts(8, 6, 6, 4), GroupSplit::Grouped(2)),
        ];
        for (channels, expected) in cases {
            assert_eq!(GroupSplit::of(&channels), expected);
        }
    }

    #[test]
    fn groups_read_from_the_operands_in_their_own_layouts() {
        let forward = ConvChannelOperands::of(Forward).expect("a served operation");
        let shapes = |lhs, rhs, out| MatmulOperands { lhs, rhs, out };
        let grouped = shapes(&[1, 6, 6, 64][..], &[32, 3, 3, 16][..], &[1, 6, 6, 32][..]);
        assert_eq!(forward.grouping(&grouped), Ok(ConvGrouping::Grouped(4)));
        let whole = shapes(&[1, 6, 6, 64][..], &[32, 3, 3, 64][..], &[1, 6, 6, 32][..]);
        assert_eq!(forward.grouping(&whole), Ok(ConvGrouping::Whole));
        let weight = ConvChannelOperands::of(BackwardWeight).expect("a served operation");
        let grad = shapes(&[1, 6, 6, 64][..], &[1, 6, 6, 32][..], &[32, 3, 3, 16][..]);
        assert_eq!(weight.grouping(&grad), Ok(ConvGrouping::Grouped(4)));
    }

    #[test]
    fn groups_decline_by_name() {
        let forward = ConvChannelOperands::of(Forward).expect("a served operation");
        let declined = |lhs: &[usize], rhs: &[usize], out: &[usize]| {
            forward.grouping(&MatmulOperands { lhs, rhs, out })
        };
        assert_eq!(
            declined(&[1, 6, 6, 64], &[32, 3, 3, 24], &[1, 6, 6, 32]),
            Err(ConvDecline::Groups)
        );
        assert_eq!(
            declined(&[1, 6, 6, 64], &[30, 3, 3, 16], &[1, 6, 6, 30]),
            Err(ConvDecline::Groups)
        );
        assert_eq!(
            declined(&[1, 6, 6, 64], &[32, 3, 3, 16], &[1, 6, 6, 30]),
            Err(ConvDecline::OutChannels)
        );
    }

    #[test]
    fn one_channel_a_group_is_depthwise() {
        let forward = ConvChannelOperands::of(Forward).expect("a served operation");
        let shapes = MatmulOperands {
            lhs: &[1, 6, 6, 16][..],
            rhs: &[16, 3, 3, 1][..],
            out: &[1, 6, 6, 16][..],
        };
        assert_eq!(forward.grouping(&shapes), Ok(ConvGrouping::Depthwise));
    }

    #[test]
    fn a_lone_channel_runs_per_channel_only_where_asked() {
        let forward = ConvChannelOperands::of(Forward).expect("a served operation");
        let shapes = MatmulOperands {
            lhs: &[1, 6, 6, 1][..],
            rhs: &[1, 3, 3, 1][..],
            out: &[1, 6, 6, 1][..],
        };
        let grouping = |lone_channel| forward.grouping_with(lone_channel, &shapes);
        assert_eq!(
            grouping(LoneChannelKind::Contracted),
            Ok(ConvGrouping::Whole)
        );
        assert_eq!(
            grouping(LoneChannelKind::PerChannel),
            Ok(ConvGrouping::Depthwise)
        );
    }

    #[test]
    fn counts_name_their_grouping() {
        assert_eq!(ConvGrouping::of_counts(16, 1, 1), ConvGrouping::Depthwise);
        assert_eq!(ConvGrouping::of_counts(1, 1, 1), ConvGrouping::Whole);
        assert_eq!(ConvGrouping::of_counts(16, 1, 2), ConvGrouping::Grouped(16));
        assert_eq!(ConvGrouping::of_counts(16, 2, 1), ConvGrouping::Grouped(16));
    }

    #[test]
    fn a_group_count_names_its_grouping() {
        assert_eq!(ConvGrouping::from_group_count(0), ConvGrouping::Whole);
        assert_eq!(ConvGrouping::from_group_count(1), ConvGrouping::Whole);
        assert_eq!(ConvGrouping::from_group_count(3), ConvGrouping::Grouped(3));
    }
}
