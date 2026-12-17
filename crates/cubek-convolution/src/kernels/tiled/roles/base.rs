use super::dimensions::{ConvContractedDimensions, ConvFreeDimensions, SpatialDimensions};
use super::extents::{ConvExtents, ViewDim};
use super::flatten::ConvFlatten;
use super::gather::ConvGather;
use super::groups::{ConvChannelOperands, ConvGrouping};
use super::phases::ConvPhasing;
use super::views::ViewOrder;
use crate::components::ConvolutionOperation;
use crate::kernels::tiled::{B, CI, CO, ConvDecline, ConvDimension, G, P, SPLIT, SpatialDimCount};
use crate::launch::SpatialWindow;
use cubecl::tile::Dimension;
use cubecl::tile::launch::Decline;
use cubecl::tile::layout::ElemAlignment;
use cubek_microkernel::matmul::{MatmulDimensions, MatmulLayout, MatmulOperand, MatmulOperands};

/// Which dimension of the space plays which part in an operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConvRoles {
    /// The operation these roles are of.
    pub operation: ConvolutionOperation,
    /// The spatial dims of the convolution.
    pub spatial_dims: SpatialDimCount,
    /// Whether the channels are split by group: the group is then the first free dimension, or
    /// the last where each group is one channel.
    pub grouping: ConvGrouping,
    /// Whether the strided dims are split into phases: each phase is then a free dimension, after
    /// the group, that the rhs and the output are bound over and the gathered input is not.
    pub phasing: ConvPhasing,
    /// Whether the batch and the output positions run flattened into one dimension
    /// ([`flattened`](Self::flattened)).
    pub flatten: ConvFlatten,
    /// Where the group count is read from.
    pub channels: ConvChannelOperands,
    pub free: ConvFreeDimensions,
    pub contracted: ConvContractedDimensions,
    /// The dimensions of the space, the rows before the columns: the planes of a cube take them in
    /// the space's order.
    pub space: Vec<Dimension>,
    /// The dimensions the gathered input is read over, the contracted run just before the free one:
    /// a matrix instruction takes its operands' dimensions in that order.
    pub lhs: Vec<Dimension>,
    /// The dimensions the rhs is bound by, in the order the instruction reads them. A phase
    /// dimension is not an axis of its buffer: a tap axis is addressed by a phase and a tap.
    pub rhs: Vec<Dimension>,
    /// The order the rhs's view lists the dims of its buffer in, as split by group.
    pub rhs_order: ViewOrder,
    /// The order the output's view lists the dims of its buffer in.
    pub out_order: ViewOrder,
    /// The dimension each operand's buffer is contiguous along: the one its vectors run along.
    pub inner: MatmulOperands<Dimension>,
    /// How the gathered input is addressed.
    pub gather: ConvGather,
    pub extents: ConvExtents,
    /// What the window's extents are declined with where they do not yield the output's.
    pub extent_mismatch: ConvDecline,
}

impl ConvRoles {
    /// The roles `operation` gives the dimensions of the space of a convolution with one spatial
    /// dim for each of `windows`, with the channels as `grouping` says. Only a data backward over
    /// a strided window is split into phases ([`ConvPhasing::of`]).
    ///
    /// # Errors
    ///
    /// [`ConvDecline::NoSpatialDim`], for no spatial dim, [`ConvDecline::TooManySpatialDims`], for
    /// more than [`ConvDimension::MAX_SPATIAL_DIM_COUNT`], [`ConvDecline::Transposed`], for a
    /// transposed forward, and [`ConvDecline::Depthwise`], for a depthwise grouping of any
    /// operation but the forward.
    pub fn of(
        operation: ConvolutionOperation,
        grouping: ConvGrouping,
        windows: &[SpatialWindow],
    ) -> Result<Self, Decline> {
        let spatial_dims = SpatialDimCount(windows.len());
        if spatial_dims.0 == 0 {
            return Err(ConvDecline::NoSpatialDim.into());
        }
        if spatial_dims.0 > ConvDimension::MAX_SPATIAL_DIM_COUNT {
            return Err(ConvDecline::TooManySpatialDims.into());
        }
        let channels = ConvChannelOperands::of(operation)?;
        if grouping.is_depthwise() && operation != ConvolutionOperation::Forward {
            return Err(ConvDecline::Depthwise.into());
        }
        let phasing = ConvPhasing::of(operation, windows.iter().copied());
        let spatial = SpatialDimensions::new(spatial_dims, grouping, phasing);
        let build = match operation {
            ConvolutionOperation::Forward if grouping.is_depthwise() => Self::depthwise_forward,
            ConvolutionOperation::Forward => Self::forward,
            ConvolutionOperation::BackwardWeight => Self::backward_weight,
            ConvolutionOperation::BackwardData | ConvolutionOperation::ForwardTransposed => {
                Self::backward_data
            }
        };
        Ok(build(&spatial, channels))
    }

    /// The dimensions a forward's bias is bound by: one value for each output channel of each
    /// group.
    pub fn bias_dimensions(&self) -> Vec<Dimension> {
        [self.grouping.dimensions(), &[CO]].concat()
    }

    /// The dimensions of the rhs buffer's own axes: [`Self::rhs`] without the phases, [`P`] once
    /// for each axis it flattens, each a stored piece of it.
    pub fn rhs_axes(&self) -> Vec<Dimension> {
        let axes = self.rhs.iter().copied().filter(|&axis| axis != SPLIT);
        self.pieces(self.without_phases(axes))
    }

    /// These roles with the batch and the output dimensions flattened into one, [`P`], run in their
    /// place: a forward's or an unphased data backward's rows, so a cube's rows cross from one
    /// image into the next, or a weight backward's contraction, walked in whole steps rather than a
    /// row at a time.
    ///
    /// # Panics
    ///
    /// For a phased data backward's roles, which
    /// [`ConvProblem::flattenable`](super::super::ConvProblem::flattenable) refuses.
    pub fn flattened(mut self) -> Self {
        assert!(
            self.phasing == ConvPhasing::Whole,
            "ConvRoles::flattened: a phased data backward does not flatten its output positions"
        );
        let merged = self.flattened_dimensions();
        let flatten = |dimensions: &[Dimension]| -> Vec<Dimension> {
            let mut flattened = Vec::with_capacity(dimensions.len());
            for &dimension in dimensions {
                match (dimension == merged[0], merged.contains(&dimension)) {
                    (true, _) => flattened.push(P),
                    (false, true) => {}
                    (false, false) => flattened.push(dimension),
                }
            }
            flattened
        };
        self.free = ConvFreeDimensions::split(&flatten(&self.free.in_order().collect::<Vec<_>>()));
        self.contracted = ConvContractedDimensions::split(&flatten(
            &self.contracted.in_order().collect::<Vec<_>>(),
        ));
        self.space = flatten(&self.space);
        self.lhs = flatten(&self.lhs);
        self.rhs = flatten(&self.rhs);
        self.flatten = ConvFlatten::Flattened;
        self
    }

    /// These roles with the pieces of a split contraction ([`SPLIT`]) as the first free
    /// dimension, so that each takes cubes of its own, and with its own partial in the output.
    pub fn split(mut self) -> Self {
        let first = |dimensions: &[Dimension]| [&[SPLIT], dimensions].concat();
        let free = first(&self.free.in_order().collect::<Vec<_>>());
        self.space = (self.contracted.in_order())
            .chain(free.iter().copied())
            .collect();
        self.free = ConvFreeDimensions::split(&free);
        self.lhs = first(&self.lhs);
        self.rhs = first(&self.rhs);
        self
    }

    /// `dimensions` with [`P`] back as the dimensions it flattens, where it is flattened.
    pub fn unflattened(&self, dimensions: &[Dimension]) -> Vec<Dimension> {
        (dimensions.iter())
            .flat_map(|&dimension| match dimension == P {
                true => self.flattened_dimensions(),
                false => vec![dimension],
            })
            .collect()
    }

    /// The dimensions that address the gathered input's spatial axes: the outputs, or [`P`]
    /// flattening them, and the taps.
    pub fn gathered(&self) -> impl Iterator<Item = Dimension> + '_ {
        (self.lhs.iter().copied()).filter(|&dimension| {
            matches!(
                ConvDimension::from_dimension(dimension),
                ConvDimension::Out(_) | ConvDimension::Tap(_) | ConvDimension::Positions
            )
        })
    }

    /// The dimensions the output is addressed by: [`Self::free`] without the phases, [`P`] once
    /// where it flattens the output axes.
    pub fn out_coordinates(&self) -> impl Iterator<Item = Dimension> + '_ {
        self.without_phases(self.free.in_order())
    }

    /// The dimensions of the output buffer's own axes: [`Self::free`] without the phases, [`P`]
    /// once for each output axis it flattens, each a stored piece of it.
    pub fn out_axes(&self) -> Vec<Dimension> {
        self.pieces(self.without_phases(self.free.in_order()))
    }

    /// The dimensions [`P`] merges, outermost first: the batch and the output dimensions.
    pub fn flattened_dimensions(&self) -> Vec<Dimension> {
        [B].into_iter()
            .chain(self.spatial().map(|[out, _]| out))
            .collect()
    }

    /// The spatial `[out, tap]` dimension pairs, one per spatial dim of the gathered input.
    pub fn spatial(&self) -> impl Iterator<Item = [Dimension; 2]> {
        ConvDimension::spatial(self.spatial_dims)
    }

    /// The dimension a kernel leaves to its launch: the batch where it is a free dimension, or
    /// [`P`] where the batch is flattened into it. The weight backward contracts the batch, so it
    /// stays compiled in there.
    pub fn dynamic(&self) -> Option<Dimension> {
        [B, P]
            .into_iter()
            .find(|&dimension| self.free.in_order().any(|free| free == dimension))
    }

    /// How each operand's buffer lies against the product's own `[m, k]`, `[k, n]` and `[m, n]`:
    /// row where it runs along the second of them, col along the first.
    pub fn layouts(&self) -> MatmulOperands<MatmulLayout> {
        let dimensions = self.dimensions();
        let layout = |operand: MatmulOperand| {
            let along = dimensions.dim(self.inner.get(operand));
            MatmulLayout::along(along.map(|dim| MatmulDimensions::MNK.of(dim)), operand)
        };
        MatmulOperands {
            lhs: layout(MatmulOperand::Lhs),
            rhs: layout(MatmulOperand::Rhs),
            out: layout(MatmulOperand::Out),
        }
    }

    /// The dimension across where the rhs lies along it too, as a flattened grouped
    /// convolution's groups: each position across then holds a block of the rhs of its own.
    pub fn rhs_across(&self) -> Option<Dimension> {
        (self.free.across).filter(|across| self.rhs.contains(across))
    }

    /// The dimensions of the instruction's rows, columns and contracted cells.
    pub fn dimensions(&self) -> MatmulDimensions {
        MatmulDimensions {
            m: self.free.m,
            n: self.free.n,
            k: self.contracted.k,
        }
    }

    /// The dimensions a plane window launch lays its planes over: the rows, the columns, the one
    /// across and the outer ones.
    pub fn plane_dimensions(&self) -> impl Iterator<Item = Dimension> + '_ {
        let free = &self.free;
        [free.m, free.n]
            .into_iter()
            .chain(free.across)
            .chain(free.outer.iter().copied())
    }

    /// `shapes`, the operation's operands in their own layouts and split by group where the roles
    /// are grouped, as each is viewed through the roles' `rhs_order` and
    /// `out_order`.
    pub fn views(&self, shapes: &MatmulOperands<Vec<usize>>) -> MatmulOperands<Vec<usize>> {
        let view =
            |order: ViewOrder, shape: &[usize]| order.view(self.spatial_dims, self.grouping, shape);
        MatmulOperands {
            lhs: shapes.lhs.clone(),
            rhs: view(self.rhs_order, &shapes.rhs),
            out: view(self.out_order, &shapes.out),
        }
    }

    /// The alignments of dense buffers of `shapes`, which are already split by group where the
    /// roles are grouped, as the rhs and the output are viewed through the roles'
    /// `rhs_order` and `out_order`.
    ///
    /// # Assumptions
    ///
    /// Every shape of `shapes` has at least one dim.
    ///
    /// # Panics
    ///
    /// On a shape with no dim, against the assumption.
    pub fn dense_alignments(
        &self,
        shapes: &MatmulOperands<Vec<usize>>,
    ) -> MatmulOperands<ElemAlignment> {
        let dense = |shape: &[usize], order: ViewOrder| {
            let mut strides = vec![1; shape.len()];
            for dim in (0..shape.len() - 1).rev() {
                strides[dim] = strides[dim + 1] * shape[dim + 1];
            }
            ElemAlignment::new(
                &order.view(self.spatial_dims, self.grouping, shape),
                &order.view(self.spatial_dims, self.grouping, &strides),
            )
        };
        MatmulOperands {
            lhs: dense(&shapes.lhs, ViewOrder::Stored),
            rhs: dense(&shapes.rhs, self.rhs_order),
            out: dense(&shapes.out, self.out_order),
        }
    }
}

impl ConvRoles {
    /// `dimensions` without the phase dimensions.
    fn without_phases(
        &self,
        dimensions: impl IntoIterator<Item = Dimension>,
    ) -> impl Iterator<Item = Dimension> {
        let phases = self.phasing.dimensions();
        dimensions
            .into_iter()
            .filter(move |dimension| !phases.contains(dimension))
    }

    fn forward(spatial: &SpatialDimensions, channels: ConvChannelOperands) -> Self {
        use MatmulOperand::{Lhs, Out, Rhs};
        let groups = spatial.grouping.dimensions();
        let split = spatial.grouping.dimension_count();
        let free = [groups, &[B], &spatial.outs, &[CO]].concat();
        let contracted = [&spatial.taps[..], &[CI]].concat();
        Self {
            operation: ConvolutionOperation::Forward,
            spatial_dims: spatial.spatial_dims,
            grouping: spatial.grouping,
            phasing: ConvPhasing::Whole,
            flatten: ConvFlatten::Unflattened,
            channels,
            space: [&free[..], &contracted].concat(),
            free: ConvFreeDimensions::split(&free),
            contracted: ConvContractedDimensions::split(&contracted),
            lhs: [groups, &[B], &spatial.outs, &spatial.taps, &[CI]].concat(),
            rhs: [groups, &[CO], &spatial.taps, &[CI]].concat(),
            rhs_order: ViewOrder::Stored,
            out_order: ViewOrder::GroupsFirst,
            inner: MatmulOperands {
                lhs: CI,
                rhs: CI,
                out: CO,
            },
            gather: ConvGather::Window,
            extents: ConvExtents {
                batch: ViewDim::at(Lhs, 0),
                groups: spatial.groups(),
                gathered: spatial.run(Lhs, 1),
                channels_in: spatial.channels(Lhs),
                channels_out: ViewDim::at(Rhs, split),
                kernel: spatial.run(Rhs, 1 + split),
                out: spatial.run(Out, 1 + split),
            },
            extent_mismatch: ConvDecline::ForwardExtent,
        }
    }

    /// A forward of one input and one output channel a group: the channels are the columns of
    /// every operand and the taps alone are contracted. The weight `[c, taps.., 1]` is read as
    /// `[taps.., c]`.
    fn depthwise_forward(spatial: &SpatialDimensions, channels: ConvChannelOperands) -> Self {
        use MatmulOperand::{Lhs, Out, Rhs};
        let free = [&[B][..], &spatial.outs, &[G]].concat();
        let contracted = spatial.taps.clone();
        let channels_dim = ViewDim::at(Lhs, spatial.spatial_dims.0 + 1);
        Self {
            operation: ConvolutionOperation::Forward,
            spatial_dims: spatial.spatial_dims,
            grouping: spatial.grouping,
            phasing: ConvPhasing::Whole,
            flatten: ConvFlatten::Unflattened,
            channels,
            space: [&free[..], &contracted].concat(),
            free: ConvFreeDimensions::split(&free),
            contracted: ConvContractedDimensions::split(&contracted),
            lhs: [&[B][..], &spatial.outs, &spatial.taps, &[G]].concat(),
            rhs: [&spatial.taps[..], &[G]].concat(),
            rhs_order: ViewOrder::FiltersLast,
            out_order: ViewOrder::Stored,
            inner: MatmulOperands {
                lhs: G,
                rhs: G,
                out: G,
            },
            gather: ConvGather::Window,
            extents: ConvExtents {
                batch: ViewDim::at(Lhs, 0),
                groups: Some(channels_dim),
                gathered: spatial.run(Lhs, 1),
                // One channel a group: `ConvProblem::from_views` reads neither.
                channels_in: channels_dim,
                channels_out: channels_dim,
                kernel: spatial.run(Rhs, 0),
                out: spatial.run(Out, 1),
            },
            extent_mismatch: ConvDecline::ForwardExtent,
        }
    }

    fn backward_weight(spatial: &SpatialDimensions, channels: ConvChannelOperands) -> Self {
        use MatmulOperand::{Lhs, Out, Rhs};
        let groups = spatial.grouping.dimensions();
        let split = spatial.grouping.dimension_count();
        let free = [groups, &spatial.taps, &[CI, CO]].concat();
        let contracted = [&[B][..], &spatial.outs].concat();
        Self {
            operation: ConvolutionOperation::BackwardWeight,
            spatial_dims: spatial.spatial_dims,
            grouping: spatial.grouping,
            phasing: ConvPhasing::Whole,
            flatten: ConvFlatten::Unflattened,
            channels,
            space: [&contracted[..], &free].concat(),
            free: ConvFreeDimensions::split(&free),
            contracted: ConvContractedDimensions::split(&contracted),
            lhs: [groups, &spatial.taps, &[B], &spatial.outs, &[CI]].concat(),
            rhs: [groups, &[B], &spatial.outs, &[CO]].concat(),
            rhs_order: ViewOrder::GroupsFirst,
            out_order: ViewOrder::ChannelsOutLast,
            inner: MatmulOperands {
                lhs: CI,
                rhs: CO,
                out: CI,
            },
            gather: ConvGather::Window,
            extents: ConvExtents {
                batch: ViewDim::at(Lhs, 0),
                groups: spatial.groups(),
                gathered: spatial.run(Lhs, 1),
                channels_in: spatial.channels(Lhs),
                channels_out: spatial.channels(Out),
                kernel: spatial.run(Out, split),
                out: spatial.run(Rhs, 1 + split),
            },
            extent_mismatch: ConvDecline::WeightGradExtent,
        }
    }

    fn backward_data(spatial: &SpatialDimensions, channels: ConvChannelOperands) -> Self {
        use MatmulOperand::{Lhs, Out, Rhs};
        let groups = spatial.grouping.dimensions();
        let split = spatial.grouping.dimension_count();
        let phases = spatial.phasing.dimensions();
        let free = [groups, &phases, &[B], &spatial.outs, &[CI]].concat();
        let contracted = [&spatial.taps[..], &[CO]].concat();
        Self {
            operation: ConvolutionOperation::BackwardData,
            spatial_dims: spatial.spatial_dims,
            grouping: spatial.grouping,
            phasing: spatial.phasing.clone(),
            flatten: ConvFlatten::Unflattened,
            channels,
            space: [&free[..], &contracted].concat(),
            free: ConvFreeDimensions::split(&free),
            contracted: ConvContractedDimensions::split(&contracted),
            lhs: [groups, &[B], &spatial.outs, &spatial.taps, &[CO]].concat(),
            rhs: [groups, &phases, &spatial.taps, &[CO, CI]].concat(),
            rhs_order: ViewOrder::ChannelsOutAfterTaps,
            out_order: ViewOrder::GroupsFirst,
            inner: MatmulOperands {
                lhs: CO,
                rhs: CI,
                out: CI,
            },
            gather: ConvGather::Gradient,
            extents: ConvExtents {
                batch: ViewDim::at(Lhs, 0),
                groups: spatial.groups(),
                gathered: spatial.run(Lhs, 1),
                channels_in: spatial.channels(Out),
                channels_out: spatial.channels(Lhs),
                kernel: spatial.run(Rhs, split),
                out: spatial.run(Out, 1 + split),
            },
            extent_mismatch: ConvDecline::DataGradExtent,
        }
    }

    /// `dimensions` with [`P`] once for each dimension it merges: a buffer's axes, each a stored
    /// piece of it.
    fn pieces(&self, dimensions: impl IntoIterator<Item = Dimension>) -> Vec<Dimension> {
        let pieces = |dimension: Dimension| match dimension == P {
            true => vec![P; self.flattened_dimensions().len()],
            false => vec![dimension],
        };
        dimensions.into_iter().flat_map(pieces).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::tiled::G;
    use crate::launch::EndPadding;
    use ConvolutionOperation::{BackwardData, BackwardWeight, Forward};
    use std::collections::HashSet;

    const OPERATIONS: [ConvolutionOperation; 3] = [Forward, BackwardWeight, BackwardData];

    /// `strides.len()` windows of those strides.
    fn windows(strides: &[usize]) -> Vec<SpatialWindow> {
        (strides.iter())
            .map(|&stride| SpatialWindow {
                stride,
                padding: 1,
                dilation: 1,
                end: EndPadding::AsBeginning,
            })
            .collect()
    }

    /// `count` spatial dims at stride 1.
    fn unit_windows(count: usize) -> Vec<SpatialWindow> {
        windows(&vec![1; count])
    }

    /// Only a forward is computed channel by channel.
    #[test]
    fn a_depthwise_backward_is_refused_by_name() {
        for operation in [BackwardWeight, BackwardData] {
            assert_eq!(
                ConvRoles::of(operation, ConvGrouping::Depthwise, &unit_windows(2)),
                Err(ConvDecline::Depthwise.into())
            );
        }
    }

    /// The channels of a depthwise forward are the columns of every operand, and its taps the
    /// whole contraction.
    #[test]
    fn a_depthwise_forward_contracts_its_taps_alone() {
        let roles = ConvRoles::of(Forward, ConvGrouping::Depthwise, &unit_windows(2))
            .expect("a forward is served");
        let taps = [0, 1].map(|dim| ConvDimension::Tap(dim).as_dimension());
        assert_eq!(roles.rhs, [taps[0], taps[1], G]);
        assert_eq!(roles.space[roles.space.len() - 2..], taps);
        assert_eq!(roles.inner.lhs, G);
        assert_eq!(roles.inner.out, G);
    }

    /// A transposed forward is no operation of the tiled convolution, which states it as the data
    /// backward at a stride.
    #[test]
    fn the_transposed_forward_is_refused_by_name() {
        assert_eq!(
            ConvRoles::of(
                ConvolutionOperation::ForwardTransposed,
                ConvGrouping::Whole,
                &unit_windows(2)
            ),
            Err(ConvDecline::Transposed.into())
        );
    }

    /// A flattened forward runs its rows along the batch and the output positions, with nothing
    /// across, while its output keeps an axis for the batch and each output dimension, a piece of
    /// `P`.
    #[test]
    fn a_flattened_forward_runs_its_rows_along_the_positions() {
        let roles = ConvRoles::of(Forward, ConvGrouping::Whole, &unit_windows(2))
            .expect("a served operation")
            .flattened();
        let [[oh, rh], [ow, rw]] = [0, 1].map(|dim| {
            [
                ConvDimension::Out(dim).as_dimension(),
                ConvDimension::Tap(dim).as_dimension(),
            ]
        });
        assert_eq!(roles.free.in_order().collect::<Vec<_>>(), [P, CO]);
        assert_eq!((roles.free.across, roles.dimensions().m), (None, P));
        assert_eq!(roles.lhs, [P, rh, rw, CI]);
        assert_eq!(roles.unflattened(&roles.lhs), [B, oh, ow, rh, rw, CI]);
        assert_eq!(roles.gathered().collect::<Vec<_>>(), [P, rh, rw]);
        assert_eq!(roles.out_axes(), [P, P, P, CO]);
        assert_eq!(roles.dynamic(), Some(P));
    }

    /// An unphased data backward flattens as a forward does: its rows run along the positions of
    /// the input gradient, whose window over the output gradient they gather.
    #[test]
    fn a_flattened_data_backward_runs_its_rows_along_the_positions() {
        let roles = ConvRoles::of(BackwardData, ConvGrouping::Whole, &unit_windows(2))
            .expect("a served operation");
        let flattened = roles.clone().flattened();
        assert_eq!(flattened.dimensions().m, P);
        assert_eq!(flattened.unflattened(&flattened.lhs), roles.lhs);
        assert_eq!(
            flattened.unflattened(&flattened.free.in_order().collect::<Vec<_>>()),
            roles.free.in_order().collect::<Vec<_>>()
        );
        assert_eq!(flattened.dynamic(), Some(P));
    }

    /// A flattened weight backward contracts the batch and the output positions as one dimension,
    /// with nothing beside it, which both operands it reads hold as pieces or digits of `P`.
    #[test]
    fn a_flattened_weight_backward_contracts_the_positions_as_one() {
        let roles = ConvRoles::of(BackwardWeight, ConvGrouping::Whole, &unit_windows(2))
            .expect("a served operation")
            .flattened();
        let [[oh, rh], [ow, rw]] = [0, 1].map(|dim| {
            [
                ConvDimension::Out(dim).as_dimension(),
                ConvDimension::Tap(dim).as_dimension(),
            ]
        });
        assert_eq!(roles.contracted.in_order().collect::<Vec<_>>(), [P]);
        assert_eq!(roles.contracted.beside, None);
        assert_eq!(roles.lhs, [rh, rw, P, CI]);
        assert_eq!(roles.unflattened(&roles.lhs), [rh, rw, B, oh, ow, CI]);
        assert_eq!(roles.rhs_axes(), [P, P, P, CO]);
        assert_eq!(roles.dynamic(), None);
    }

    #[test]
    fn no_spatial_dim_is_refused_by_name() {
        assert_eq!(
            ConvRoles::of(Forward, ConvGrouping::Whole, &unit_windows(0)),
            Err(ConvDecline::NoSpatialDim.into())
        );
    }

    #[test]
    fn spatial_dims_past_the_label_range_are_refused_by_name() {
        let max = ConvDimension::MAX_SPATIAL_DIM_COUNT;
        assert!(ConvRoles::of(Forward, ConvGrouping::Whole, &unit_windows(max)).is_ok());
        assert_eq!(
            ConvRoles::of(Forward, ConvGrouping::Whole, &unit_windows(max + 1)),
            Err(ConvDecline::TooManySpatialDims.into())
        );
    }

    /// Over two spatial dims the roles are the 2D tables.
    #[test]
    fn two_spatial_dims_state_the_two_dimensional_tables() {
        let [[oh, rh], [ow, rw]] = ConvDimension::spatial(SpatialDimCount(2))
            .collect::<Vec<_>>()
            .try_into()
            .expect("two spatial dims");
        let roles = |operation| {
            ConvRoles::of(operation, ConvGrouping::Whole, &unit_windows(2))
                .expect("a served operation")
        };
        let whole = ConvGrouping::Whole;

        let forward = roles(Forward);
        assert_eq!(forward.free.in_order().collect::<Vec<_>>(), [B, oh, ow, CO]);
        assert_eq!(
            forward.contracted.in_order().collect::<Vec<_>>(),
            [rh, rw, CI]
        );
        assert_eq!(forward.space, [B, oh, ow, CO, rh, rw, CI]);
        assert_eq!(forward.lhs, [B, oh, ow, rh, rw, CI]);
        assert_eq!(forward.rhs, [CO, rh, rw, CI]);
        assert_eq!(
            forward.rhs_order.buffer_dims(SpatialDimCount(2), whole),
            [0, 1, 2, 3]
        );
        assert_eq!(
            forward.out_order.buffer_dims(SpatialDimCount(2), whole),
            [0, 1, 2, 3]
        );
        assert_eq!(
            forward.inner,
            MatmulOperands {
                lhs: CI,
                rhs: CI,
                out: CO
            }
        );
        assert_eq!(forward.gather, ConvGather::Window);
        assert_eq!(forward.extent_mismatch, ConvDecline::ForwardExtent);

        let weight = roles(BackwardWeight);
        assert_eq!(weight.free.in_order().collect::<Vec<_>>(), [rh, rw, CI, CO]);
        assert_eq!(
            weight.contracted.in_order().collect::<Vec<_>>(),
            [B, oh, ow]
        );
        assert_eq!(weight.space, [B, oh, ow, rh, rw, CI, CO]);
        assert_eq!(weight.lhs, [rh, rw, B, oh, ow, CI]);
        assert_eq!(weight.rhs, [B, oh, ow, CO]);
        assert_eq!(
            weight.rhs_order.buffer_dims(SpatialDimCount(2), whole),
            [0, 1, 2, 3]
        );
        assert_eq!(
            weight.out_order.buffer_dims(SpatialDimCount(2), whole),
            [1, 2, 3, 0]
        );
        assert_eq!(
            weight.inner,
            MatmulOperands {
                lhs: CI,
                rhs: CO,
                out: CI
            }
        );
        assert_eq!(weight.gather, ConvGather::Window);
        assert_eq!(weight.extent_mismatch, ConvDecline::WeightGradExtent);

        let data = roles(BackwardData);
        assert_eq!(data.free.in_order().collect::<Vec<_>>(), [B, oh, ow, CI]);
        assert_eq!(data.contracted.in_order().collect::<Vec<_>>(), [rh, rw, CO]);
        assert_eq!(data.space, [B, oh, ow, CI, rh, rw, CO]);
        assert_eq!(data.lhs, [B, oh, ow, rh, rw, CO]);
        assert_eq!(data.rhs, [rh, rw, CO, CI]);
        assert_eq!(
            data.rhs_order.buffer_dims(SpatialDimCount(2), whole),
            [1, 2, 0, 3]
        );
        assert_eq!(
            data.out_order.buffer_dims(SpatialDimCount(2), whole),
            [0, 1, 2, 3]
        );
        assert_eq!(
            data.inner,
            MatmulOperands {
                lhs: CO,
                rhs: CI,
                out: CI
            }
        );
        assert_eq!(data.gather, ConvGather::Gradient);
        assert_eq!(data.extent_mismatch, ConvDecline::DataGradExtent);
    }

    /// Over two spatial dims, grouped, the group leads the free dimensions of every operation and
    /// the views list it first.
    #[test]
    fn grouped_roles_put_the_group_first_among_the_free_dimensions() {
        let grouped = ConvGrouping::Grouped(2);
        let [[oh, rh], [ow, rw]] = ConvDimension::spatial(SpatialDimCount(2))
            .collect::<Vec<_>>()
            .try_into()
            .expect("two spatial dims");
        let roles = |operation| {
            ConvRoles::of(operation, grouped, &unit_windows(2)).expect("a served operation")
        };
        let dims = SpatialDimCount(2);

        let forward = roles(Forward);
        assert_eq!(
            forward.free.in_order().collect::<Vec<_>>(),
            [G, B, oh, ow, CO]
        );
        assert_eq!(forward.free.outer, [G, B]);
        assert_eq!(forward.lhs, [G, B, oh, ow, rh, rw, CI]);
        assert_eq!(forward.rhs, [G, CO, rh, rw, CI]);
        assert_eq!(forward.bias_dimensions(), [G, CO]);
        assert_eq!(
            forward.rhs_order.buffer_dims(dims, grouped),
            [0, 1, 2, 3, 4]
        );
        assert_eq!(
            forward.out_order.buffer_dims(dims, grouped),
            [3, 0, 1, 2, 4]
        );

        let weight = roles(BackwardWeight);
        assert_eq!(
            weight.free.in_order().collect::<Vec<_>>(),
            [G, rh, rw, CI, CO]
        );
        assert_eq!(
            weight.contracted.in_order().collect::<Vec<_>>(),
            [B, oh, ow]
        );
        assert_eq!(weight.rhs, [G, B, oh, ow, CO]);
        assert_eq!(weight.rhs_order.buffer_dims(dims, grouped), [3, 0, 1, 2, 4]);
        assert_eq!(weight.out_order.buffer_dims(dims, grouped), [0, 2, 3, 4, 1]);

        let data = roles(BackwardData);
        assert_eq!(data.free.in_order().collect::<Vec<_>>(), [G, B, oh, ow, CI]);
        assert_eq!(data.rhs, [G, rh, rw, CO, CI]);
        assert_eq!(data.rhs_order.buffer_dims(dims, grouped), [0, 2, 3, 1, 4]);
        assert_eq!(data.out_order.buffer_dims(dims, grouped), [3, 0, 1, 2, 4]);
    }

    /// Whatever the spatial count and the grouping, every dimension of the space is named once, the
    /// operands' dimensions cover it, and a view lists each dim of its buffer once.
    #[test]
    fn roles_of_any_spatial_count_name_each_dimension_once() {
        for operation in OPERATIONS {
            for count in [1, 3] {
                for grouping in [ConvGrouping::Whole, ConvGrouping::Grouped(2)] {
                    let spatial_dims = SpatialDimCount(count);
                    let roles = ConvRoles::of(operation, grouping, &unit_windows(count))
                        .expect("a served operation");
                    let groups = grouping.dimensions().len();
                    let space: HashSet<Dimension> = roles.space.iter().copied().collect();
                    assert_eq!(space.len(), roles.space.len(), "{operation:?} {count}");
                    assert_eq!(space.len(), 2 * count + 3 + groups, "{operation:?} {count}");
                    let named: HashSet<Dimension> =
                        [&roles.lhs, &roles.rhs, &roles.free.in_order().collect()]
                            .into_iter()
                            .flatten()
                            .copied()
                            .collect();
                    assert_eq!(named, space, "{operation:?} {count}");
                    for order in [roles.rhs_order, roles.out_order] {
                        let mut listed = order.buffer_dims(spatial_dims, grouping);
                        listed.sort_unstable();
                        assert_eq!(listed, (0..count + 2 + groups).collect::<Vec<_>>());
                    }
                }
            }
        }
    }

    /// A strided data backward adds a phase dimension to the free and rhs dimensions of each
    /// strided dim, after the group, and to nothing else.
    #[test]
    fn a_strided_data_backward_adds_a_free_phase_dimension_for_each_strided_dim() {
        let [[oh, rh], [ow, rw]] = ConvDimension::spatial(SpatialDimCount(2))
            .collect::<Vec<_>>()
            .try_into()
            .expect("two spatial dims");
        let (ph, pw) = (
            ConvDimension::Phase(0).as_dimension(),
            ConvDimension::Phase(1).as_dimension(),
        );
        let roles = |grouping, strides: Vec<usize>| {
            ConvRoles::of(BackwardData, grouping, &windows(&strides)).expect("a served operation")
        };

        let both = roles(ConvGrouping::Whole, vec![2, 2]);
        assert_eq!(
            both.free.in_order().collect::<Vec<_>>(),
            [ph, pw, B, oh, ow, CI]
        );
        assert_eq!(both.free.outer, [ph, pw, B]);
        assert_eq!(both.out_axes(), [B, oh, ow, CI]);
        assert_eq!(both.rhs, [ph, pw, rh, rw, CO, CI]);
        assert_eq!(both.rhs_axes(), [rh, rw, CO, CI]);
        assert_eq!(both.lhs, [B, oh, ow, rh, rw, CO]);
        assert_eq!(both.space, [ph, pw, B, oh, ow, CI, rh, rw, CO]);
        assert_eq!(both.dynamic(), Some(B));

        let one = roles(ConvGrouping::Whole, vec![1, 3]);
        assert_eq!(one.free.in_order().collect::<Vec<_>>(), [pw, B, oh, ow, CI]);
        assert_eq!(one.rhs, [pw, rh, rw, CO, CI]);

        let grouped = roles(ConvGrouping::Grouped(2), vec![2, 2]);
        assert_eq!(
            grouped.free.in_order().collect::<Vec<_>>(),
            [G, ph, pw, B, oh, ow, CI]
        );
        assert_eq!(grouped.rhs, [G, ph, pw, rh, rw, CO, CI]);
        assert_eq!(grouped.out_axes(), [G, B, oh, ow, CI]);
    }
}
