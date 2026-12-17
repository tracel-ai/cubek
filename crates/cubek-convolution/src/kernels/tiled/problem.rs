use super::tensors::ConvOperands;
use super::{
    ConvDecline, ConvFlatten, ConvGather, ConvGrouping, ConvPhasing, ConvRoles, ConvSplit,
    SpatialDim,
};
use crate::components::ConvolutionOperation;
use crate::definition::{ConvCost, ConvCostDim};
use crate::launch::{SpatialExtent, SpatialWindow, TapCount};
use core::num::NonZeroUsize;
use cubecl::ir::ElemType;
use cubecl::prelude::*;
use cubecl::tile::layout::{ElemAlignment, PhysicalAxisMap};
use cubecl::tile::{Dimension, Projection, Space};
use cubecl::tune::Work;
use cubek_matmul::definition::{MatmulElems, MatmulGlobalElems};
use cubek_microkernel::matmul::{
    MatmulDestination, MatmulLayout, MatmulOperand, MatmulOperands, MatmulReading, MatmulRows,
    MatmulWorkItem,
};
use cubek_std::microkernel::OperandSource;
use cubek_std::routine::EstimatedProblem;
use serde::{Deserialize, Serialize};

pub const B: Dimension = Dimension(0);
pub const CO: Dimension = Dimension(1);
pub const CI: Dimension = Dimension(2);
/// The group a channel belongs to, a dimension only a grouped convolution has.
pub const G: Dimension = Dimension(3);
/// The batch and the output positions flattened into one dimension ([`ConvFlatten::Flattened`]).
pub const P: Dimension = Dimension(4);
/// The piece of a split contraction a cube walks ([`ConvSplit`]).
pub const SPLIT: Dimension = Dimension(5);

/// The output dimension of each spatial dim.
pub const OUT: [Dimension; ConvDimension::MAX_SPATIAL_DIM_COUNT] = spatial_labels(0);
/// The tap dimension of each spatial dim.
pub const TAP: [Dimension; ConvDimension::MAX_SPATIAL_DIM_COUNT] = spatial_labels(1);
/// The phase dimension of each spatial dim.
pub const PHASE: [Dimension; ConvDimension::MAX_SPATIAL_DIM_COUNT] = spatial_labels(2);

/// The dimension of each spatial dim for the `part` of its labels: its out, tap or phase.
const fn spatial_labels(part: u8) -> [Dimension; ConvDimension::MAX_SPATIAL_DIM_COUNT] {
    let mut labels = [B; ConvDimension::MAX_SPATIAL_DIM_COUNT];
    let mut dim = 0;
    while dim < labels.len() {
        let first =
            ConvDimension::FIRST_SPATIAL + ConvDimension::LABEL_COUNT_PER_SPATIAL_DIM * dim as u8;
        labels[dim] = Dimension(first + part);
        dim += 1;
    }
    labels
}

/// How many spatial dims a convolution has.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpatialDimCount(pub usize);

/// What a dimension of the space measures: the one place that numbers the labels of the dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConvDimension {
    Batch,
    ChannelsOut,
    ChannelsIn,
    Groups,
    /// The batch and the output positions flattened into one dimension.
    Positions,
    /// The pieces of a split contraction.
    Split,
    /// The output dimension of a spatial dim.
    Out(usize),
    /// The tap dimension of a spatial dim, which the window slides along with its output dimension.
    Tap(usize),
    /// The phase of a strided spatial dim in a data backward: which of the stride's residues of the
    /// tap and of the input position a cell belongs to.
    Phase(usize),
}

const BATCH_LABEL: u8 = B.0;
const CHANNELS_OUT_LABEL: u8 = CO.0;
const CHANNELS_IN_LABEL: u8 = CI.0;
const GROUPS_LABEL: u8 = G.0;
const POSITIONS_LABEL: u8 = P.0;
const SPLIT_LABEL: u8 = SPLIT.0;

impl ConvDimension {
    /// The label of the first spatial dimension, which follows the channel, batch, group,
    /// positions and split labels.
    const FIRST_SPATIAL: u8 = SPLIT.0 + 1;
    /// A spatial dim takes three labels: its out, tap and phase dimensions.
    const LABEL_COUNT_PER_SPATIAL_DIM: u8 = 3;
    /// The most spatial dims whose labels, the last tap dimension included, fit in a label.
    pub const MAX_SPATIAL_DIM_COUNT: usize =
        ((u8::MAX - Self::FIRST_SPATIAL) / Self::LABEL_COUNT_PER_SPATIAL_DIM) as usize;

    /// The dimension of this measure, the label [`Self::from_dimension`] reads back.
    ///
    /// # Panics
    ///
    /// For a spatial dim of [`Self::MAX_SPATIAL_DIM_COUNT`] or more, whose label would not fit.
    pub const fn as_dimension(self) -> Dimension {
        match self {
            Self::Batch => B,
            Self::ChannelsOut => CO,
            Self::ChannelsIn => CI,
            Self::Groups => G,
            Self::Positions => P,
            Self::Split => SPLIT,
            Self::Out(dim) => OUT[dim],
            Self::Tap(dim) => TAP[dim],
            Self::Phase(dim) => PHASE[dim],
        }
    }

    /// The measure of `dimension`, a label [`Self::as_dimension`] made.
    ///
    /// # Panics
    ///
    /// On a label that is none of a convolution's.
    pub fn from_dimension(dimension: Dimension) -> Self {
        match dimension.0 {
            BATCH_LABEL => Self::Batch,
            CHANNELS_OUT_LABEL => Self::ChannelsOut,
            CHANNELS_IN_LABEL => Self::ChannelsIn,
            GROUPS_LABEL => Self::Groups,
            POSITIONS_LABEL => Self::Positions,
            SPLIT_LABEL => Self::Split,
            label if label >= Self::FIRST_SPATIAL => Self::from_spatial_label(label),
            _ => panic!("{dimension:?} is not a dimension of a convolution"),
        }
    }

    /// The `[out, tap]` dimension pair of each of `spatial_dims` spatial dims.
    pub fn spatial(spatial_dims: SpatialDimCount) -> impl Iterator<Item = [Dimension; 2]> {
        (0..spatial_dims.0)
            .map(|dim| [Self::Out(dim).as_dimension(), Self::Tap(dim).as_dimension()])
    }
}

impl ConvDimension {
    /// The measure of a spatial `label`.
    ///
    /// # Assumptions
    ///
    /// `label` is at least [`Self::FIRST_SPATIAL`].
    fn from_spatial_label(label: u8) -> Self {
        let offset = label - Self::FIRST_SPATIAL;
        let dim = usize::from(offset / Self::LABEL_COUNT_PER_SPATIAL_DIM);
        match offset % Self::LABEL_COUNT_PER_SPATIAL_DIM {
            0 => Self::Out(dim),
            1 => Self::Tap(dim),
            _ => Self::Phase(dim),
        }
    }
}

/// Whether a forward convolution adds a value to each output channel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ConvBias {
    /// The output is the sum alone.
    Absent,
    /// One value for each output channel, added to every cell of that channel.
    PerChannel,
}

/// A convolution of `group_count` blocks of channels, each a convolution of its own, and at most one bias
/// value a channel, as the host describes it. Operands are read as a matmul's: the input is the lhs.
#[derive(Debug, Clone, PartialEq)]
pub struct ConvProblem {
    pub operation: ConvolutionOperation,
    pub batch_count: usize,
    /// The blocks of channels, one for an ungrouped convolution and the channels themselves for a
    /// depthwise one.
    pub group_count: usize,
    /// The input channels of one group, one for a depthwise convolution.
    pub in_channel_count: usize,
    /// The output channels of one group, one for a depthwise convolution.
    pub out_channel_count: usize,
    /// The extents and the window of each spatial dim.
    pub spatial: Vec<SpatialDim>,
    /// The element each operand is stored in.
    pub elements: MatmulOperands<ElemType>,
    /// The element the contraction sums in.
    pub sum: ElemType,
    /// The alignment of each operand's buffer.
    pub alignments: MatmulOperands<ElemAlignment>,
    /// Bytes each operand's view starts past its buffer's own start.
    pub start_bytes: MatmulOperands<u64>,
    /// The strides of the output's axes as the roles view it ([`ConvRoles::out_axes`]); `None` for
    /// a dense output.
    pub out_strides: Option<Vec<usize>>,
    /// Whether each output channel takes a value after the sum.
    pub bias: ConvBias,
    /// Whether the batch and the output positions run flattened into one dimension.
    pub flatten: ConvFlatten,
    /// How a weight gradient's contraction is split into pieces summed afterwards, if it is.
    pub split: Option<ConvSplit>,
}

impl ConvProblem {
    /// The problem of `roles`' operation over operands whose shapes, as `roles` view them
    /// ([`ConvRoles::views`]), are `views`, summing in `dtypes`' registers.
    ///
    /// # Assumptions
    ///
    /// `views` hold every dim `roles`' extents read, and `window` has as many entries as the roles
    /// have spatial dims.
    ///
    /// # Panics
    ///
    /// On a view shorter than the dims the roles read, against the assumption.
    pub fn from_views(
        roles: &ConvRoles,
        window: &[SpatialWindow],
        views: MatmulOperands<Vec<usize>>,
        dtypes: &MatmulElems,
        alignments: MatmulOperands<ElemAlignment>,
        start_bytes: MatmulOperands<u64>,
        bias: ConvBias,
    ) -> Self {
        let extents = &roles.extents;
        let (kernel, out) = (extents.kernel.read(&views), extents.out.read(&views));
        let gathered = extents.gathered.read(&views);
        // A depthwise forward's channels are its groups, one channel each.
        let [in_channel_count, out_channel_count] = match roles.grouping.is_depthwise() {
            true => [1, 1],
            false => [
                extents.channels_in.read(&views),
                extents.channels_out.read(&views),
            ],
        };
        Self {
            operation: roles.operation,
            batch_count: extents.batch.read(&views),
            group_count: extents.groups.map_or(1, |groups| groups.read(&views)),
            in_channel_count,
            out_channel_count,
            spatial: (0..window.len())
                .map(|dim| SpatialDim {
                    gathered_cells: gathered[dim],
                    tap_count: kernel[dim],
                    out_cells: out[dim],
                    window: window[dim],
                })
                .collect(),
            elements: MatmulOperands {
                lhs: dtypes.lhs_global,
                rhs: dtypes.rhs_global,
                out: dtypes.acc_global,
            },
            sum: dtypes.acc_register,
            alignments,
            start_bytes,
            out_strides: None,
            bias,
            flatten: ConvFlatten::Unflattened,
            split: None,
        }
    }

    /// The problem the `operands` of `operation` state over `window`, each element as `dtypes`
    /// says. Their shapes are already the roles' views, as the checks that built them read each
    /// dim through those views.
    ///
    /// # Panics
    ///
    /// On a transposed forward, which [`ConvTensors`](super::ConvTensors) refuses before any
    /// operands are held.
    pub fn stated_by(
        operands: &ConvOperands,
        operation: ConvolutionOperation,
        grouping: ConvGrouping,
        window: &[SpatialWindow],
        dtypes: &MatmulElems,
    ) -> Self {
        let start = |tensor: &TensorBinding| tensor.handle.offset_start.unwrap_or(0);
        let shape = |tensor: &TensorBinding| tensor.shape.to_vec();
        let bias = match operands.bias {
            Some(_) => ConvBias::PerChannel,
            None => ConvBias::Absent,
        };
        let roles = ConvRoles::of(operation, grouping, window)
            .expect("tensors are checked when they are built");
        Self::from_views(
            &roles,
            window,
            MatmulOperands {
                lhs: shape(&operands.input),
                rhs: shape(&operands.rhs),
                out: shape(&operands.out),
            },
            dtypes,
            MatmulOperands {
                lhs: ElemAlignment::from(&operands.input),
                rhs: ElemAlignment::from(&operands.rhs),
                out: ElemAlignment::from(&operands.out),
            },
            MatmulOperands {
                lhs: start(&operands.input),
                rhs: start(&operands.rhs),
                out: start(&operands.out),
            },
            bias,
        )
        .with_out_strides(operands.out.strides.to_vec())
    }

    /// Why the window is not one a convolution steps by, or does not yield the spatial extents
    /// this problem states.
    pub fn window_mismatch(&self) -> Option<ConvDecline> {
        if self
            .spatial
            .iter()
            .any(|spatial_dim| spatial_dim.tap_count == 0)
        {
            return Some(ConvDecline::KernelEmpty);
        }
        let steps_zero = |spatial_dim: &SpatialDim| {
            spatial_dim.window.stride == 0 || spatial_dim.window.dilation == 0
        };
        if self.spatial.iter().any(steps_zero) {
            return Some(ConvDecline::WindowStepZero);
        }
        let roles = self.roles();
        let states_output = |spatial_dim: &SpatialDim| {
            let (input, output) = roles.gather.window_ends(spatial_dim);
            spatial_dim
                .window
                .output(SpatialExtent(input), TapCount(spatial_dim.tap_count))
                == output
        };
        (!self.spatial.iter().all(states_output)).then_some(roles.extent_mismatch)
    }

    /// This problem writing an output whose axes, as the roles view it, step by `strides`.
    pub fn with_out_strides(mut self, strides: Vec<usize>) -> Self {
        self.out_strides = Some(strides);
        self
    }

    /// This problem with its batch and output positions flattened or not, as `flatten` says.
    ///
    /// Flattening a problem that is not [`flattenable`](Self::flattenable) states a problem whose
    /// roles do not exist: the routine that prepares it declines it before it reads them.
    pub fn with_flatten(mut self, flatten: ConvFlatten) -> Self {
        self.flatten = flatten;
        self
    }

    /// This problem with its contraction split into at most `ceiling` equal pieces, its output
    /// then a dense `f32` partial for each. It stays whole where it is no unflattened weight
    /// gradient, or where neither the batch nor the first spatial dim divides.
    pub fn with_split(mut self, ceiling: NonZeroUsize) -> Self {
        let splittable = self.operation == ConvolutionOperation::BackwardWeight
            && self.flatten == ConvFlatten::Unflattened;
        self.split = splittable
            .then(|| ConvSplit::of(&self, ceiling.get()))
            .flatten();
        match self.split {
            Some(_) => self.into_partials(),
            None => self,
        }
    }

    /// Bytes the partials of a split contraction take.
    pub fn partial_bytes(&self) -> usize {
        (self.roles().out_axes().into_iter())
            .map(|dimension| self.extent(dimension))
            .product::<usize>()
            * self.elements.out.size()
    }

    /// Whether the batch and the output positions can run flattened into one dimension: not in a
    /// transposed forward or a phased data backward, nor over one spatial dim.
    pub fn flattenable(&self) -> bool {
        let flattens = match self.operation {
            ConvolutionOperation::Forward | ConvolutionOperation::BackwardWeight => true,
            ConvolutionOperation::BackwardData => self.phasing() == ConvPhasing::Whole,
            ConvolutionOperation::ForwardTransposed => false,
        };
        flattens && self.spatial.len() > 1
    }

    /// The roles the operation gives the dimensions of the space.
    ///
    /// # Assumptions
    ///
    /// The problem is flattened only where it is [`flattenable`](Self::flattenable).
    ///
    /// # Panics
    ///
    /// On a transposed forward, which [`ConvTensors`](super::ConvTensors) refuses before any
    /// problem is stated, and on a flattened problem that is not flattenable, against the
    /// assumption.
    pub fn roles(&self) -> ConvRoles {
        let windows: Vec<_> = self.spatial.iter().map(|dim| dim.window).collect();
        let roles = ConvRoles::of(self.operation, self.grouping(), &windows)
            .expect("a problem is stated by tensors that were checked");
        let roles = match self.flatten {
            ConvFlatten::Unflattened => roles,
            ConvFlatten::Flattened => roles.flattened(),
        };
        match self.split {
            None => roles,
            Some(_) => roles.split(),
        }
    }

    /// Whether the strided dims of this problem are split into phases.
    pub fn phasing(&self) -> ConvPhasing {
        ConvPhasing::of(
            self.operation,
            self.spatial.iter().map(|spatial_dim| spatial_dim.window),
        )
    }

    /// The alignment a view of `operand` starts at, as the launch reads it.
    pub fn start_alignment(&self, operand: MatmulOperand) -> ElemAlignment {
        ElemAlignment::at_start(
            self.start_bytes.get(operand),
            self.elements.get(operand).size(),
        )
    }

    /// What every microkernel of this problem is handed.
    pub fn work_item(&self) -> MatmulWorkItem {
        MatmulWorkItem {
            elements: self.elements,
            sum: self.sum,
            layouts: self.layouts(),
            blocks: None,
            rows: MatmulRows::Tiled,
            destination: MatmulDestination::Buffer,
            dimensions: self.roles().dimensions(),
            reading: MatmulReading::AsStored,
            sources: self.sources(),
        }
    }

    /// The dimensions of the contraction, in the order the operation lists them.
    pub fn space(&self) -> Space {
        let dimensions: Vec<_> = (self.roles().space.into_iter())
            .map(|dimension| (dimension, self.extent(dimension)))
            .collect();
        Space::new(&dimensions)
    }

    /// The cells of the output's dimension across, one where the roles have none.
    pub fn across_extent(&self) -> usize {
        (self.roles().free.across).map_or(1, |across| self.extent(across))
    }

    /// The cells of the output's outer dimensions: the boxes of the output that a launch hands out
    /// one to each of its batches.
    pub fn outer_extent(&self) -> usize {
        let outer = self.roles().free.outer;
        outer
            .into_iter()
            .map(|dimension| self.extent(dimension))
            .product()
    }

    /// What `dimension` measures in this problem.
    ///
    /// # Assumptions
    ///
    /// `dimension` is a dimension of a convolution, and a spatial one is of a dim this problem has.
    ///
    /// # Panics
    ///
    /// On a dimension that is not one, or one of a spatial dim the problem lacks, against the
    /// assumption.
    pub fn extent(&self, dimension: Dimension) -> usize {
        let whole = self.whole_extent(dimension);
        match self.split {
            Some(split) if split.along == dimension => whole / split.piece_count,
            _ => whole,
        }
    }

    /// Whether some contracted dimension has no cell, so every element of the output is a sum of
    /// nothing.
    pub fn contracts_nothing(&self) -> bool {
        let roles = self.roles();
        roles
            .contracted
            .in_order()
            .into_iter()
            .any(|dimension| self.extent(dimension) == 0)
    }

    /// The elements a kernel of this problem defines: the sum, the input and the output.
    pub fn kernel_elements(&self) -> [ElemType; 3] {
        [self.sum, self.elements.lhs, self.elements.out]
    }

    /// Whether a position can read before the input's start.
    pub fn underflows(&self) -> bool {
        self.roles().gather == ConvGather::Gradient
            || self
                .spatial
                .iter()
                .any(|spatial_dim| spatial_dim.window.padding > 0)
    }

    /// The input as the tiled contraction reads it, over [`ConvRoles::lhs`]: a channels last buffer,
    /// its channels split by group where the convolution is grouped, whose spatial dims are each
    /// addressed by an output dimension and a tap dimension. The data backward reads the gradient
    /// the other way round, at stride 1.
    pub fn input_projection(&self) -> Projection {
        let roles = self.roles();
        let spatial = roles.spatial().zip(&self.spatial).enumerate().map(
            |(dim, ([out, tap], spatial_dim))| match roles.phasing.is_phased_spatial_dim(dim) {
                true => spatial_dim.phased_gradient_map(out, tap),
                false => match self.split_chunk(out) {
                    Some(chunk) => spatial_dim
                        .window
                        .split_position_map((SPLIT, chunk), out, tap),
                    None => roles.gather.map(&spatial_dim.window, out, tap),
                },
            },
        );
        let groups = roles
            .grouping
            .dimensions()
            .iter()
            .map(|&dimension| PhysicalAxisMap::of(dimension));
        let maps: Vec<_> = [self.split_map(B)]
            .into_iter()
            .chain(spatial)
            .chain(groups)
            .chain([PhysicalAxisMap::of(roles.inner.lhs)])
            .collect();
        let projection = Projection::new(&roles.unflattened(&roles.lhs), &maps);
        match roles.flatten {
            ConvFlatten::Unflattened => projection,
            ConvFlatten::Flattened => projection.flattened(P, &self.flattened_extents(&roles)),
        }
    }

    /// The output gradient of a split weight gradient over [`ConvRoles::rhs`], the split
    /// dimension's axis addressed by a piece and a cell of it.
    pub fn split_rhs_projection(&self) -> Projection {
        let roles = self.roles();
        let maps: Vec<_> = (roles.rhs_axes().into_iter())
            .map(|dimension| self.split_map(dimension))
            .collect();
        Projection::new(&roles.rhs, &maps)
    }

    /// The weight of a phased data backward over [`ConvRoles::rhs`], whose tap axes are each
    /// addressed by a tap dimension and a phase dimension where the dim is strided.
    pub fn phased_weight_projection(&self) -> Projection {
        let roles = self.roles();
        let taps = self.spatial.iter().enumerate().map(|(dim, spatial_dim)| {
            let tap = ConvDimension::Tap(dim).as_dimension();
            match roles.phasing.phase_of_spatial_dim(dim) {
                Some(phase) => spatial_dim.phased_tap_map(tap, phase),
                None => PhysicalAxisMap::of(tap),
            }
        });
        let maps: Vec<_> = (roles.grouping.dimensions().iter())
            .map(|&dimension| PhysicalAxisMap::of(dimension))
            .chain(taps)
            .chain([PhysicalAxisMap::of(CO), PhysicalAxisMap::of(CI)])
            .collect();
        Projection::new(&roles.rhs, &maps)
    }

    /// The input gradient of a phased data backward over [`ConvRoles::free`], whose spatial axes
    /// are each addressed by an out dimension and a phase dimension where the dim is strided.
    pub fn phased_output_projection(&self) -> Projection {
        let roles = self.roles();
        let spatial = self.spatial.iter().enumerate().map(|(dim, spatial_dim)| {
            let out = ConvDimension::Out(dim).as_dimension();
            match roles.phasing.phase_of_spatial_dim(dim) {
                Some(phase) => spatial_dim.phased_out_map(out, phase),
                None => PhysicalAxisMap::of(out),
            }
        });
        let maps: Vec<_> = (roles.grouping.dimensions().iter())
            .map(|&dimension| PhysicalAxisMap::of(dimension))
            .chain([PhysicalAxisMap::of(B)])
            .chain(spatial)
            .chain([PhysicalAxisMap::of(CI)])
            .collect();
        Projection::new(&roles.free.in_order().collect::<Vec<_>>(), &maps)
    }

    /// The value of each tap map's launch coefficient ([`SpatialDim::phased_tap_map`]), the stride
    /// of each dim with a ragged phase, in the order of the weight's axes.
    pub fn phased_tap_strides(&self) -> impl Iterator<Item = u32> + '_ {
        let phasing = self.phasing();
        (self.spatial.iter().enumerate())
            .filter(move |&(dim, spatial_dim)| {
                phasing.is_phased_spatial_dim(dim) && spatial_dim.has_ragged_taps()
            })
            .map(|(_, spatial_dim)| spatial_dim.window.stride as u32)
    }

    /// Whether every position the window reads lies in the input, so no read needs a check of its
    /// own. Never for a phased problem, whose gradient read is not the forward window.
    pub fn reads_inside(&self) -> bool {
        let roles = self.roles();
        roles.gather == ConvGather::Window
            && roles.phasing == ConvPhasing::Whole
            && self.spatial.iter().all(SpatialDim::reads_inside)
    }
}

impl ConvProblem {
    /// This problem writing the dense `f32` partials of a split contraction.
    fn into_partials(mut self) -> Self {
        self.elements.out = f32::elem_type_native();
        self.alignments.out = ElemAlignment::dense_rows(1);
        self.start_bytes.out = 0;
        self.out_strides = None;
        self
    }

    /// What `dimension` measures before any split.
    fn whole_extent(&self, dimension: Dimension) -> usize {
        let phasing = self.phasing();
        match ConvDimension::from_dimension(dimension) {
            ConvDimension::Batch => self.batch_count,
            ConvDimension::ChannelsOut => self.out_channel_count,
            ConvDimension::ChannelsIn => self.in_channel_count,
            ConvDimension::Groups => self.group_count,
            ConvDimension::Positions => {
                self.batch_count
                    * self
                        .spatial
                        .iter()
                        .map(|dim| dim.out_cells)
                        .product::<usize>()
            }
            ConvDimension::Out(dim) if phasing.is_phased_spatial_dim(dim) => {
                self.spatial[dim].phased_out()
            }
            ConvDimension::Out(dim) => self.spatial[dim].out_cells,
            ConvDimension::Tap(dim) if phasing.is_phased_spatial_dim(dim) => {
                self.spatial[dim].phased_taps()
            }
            ConvDimension::Tap(dim) => self.spatial[dim].tap_count,
            ConvDimension::Phase(dim) => self.spatial[dim].window.stride,
            ConvDimension::Split => self.split.map_or(1, |split| split.piece_count),
        }
    }

    /// The cells a piece holds along `dimension`, where the contraction is split along it.
    fn split_chunk(&self, dimension: Dimension) -> Option<usize> {
        self.split
            .filter(|split| split.along == dimension)
            .map(|_| self.extent(dimension))
    }

    /// The buffer axis `dimension` runs along, `piece * chunk + cell` where it is the split one.
    fn split_map(&self, dimension: Dimension) -> PhysicalAxisMap {
        match self.split_chunk(dimension) {
            Some(chunk) => PhysicalAxisMap::disjoint(&[(SPLIT, chunk), (dimension, 1)]),
            None => PhysicalAxisMap::of(dimension),
        }
    }

    /// How the channels are grouped: per channel for a forward of one input and one output
    /// channel a group, the one operation computed that way.
    fn grouping(&self) -> ConvGrouping {
        match self.operation {
            ConvolutionOperation::Forward => ConvGrouping::of_counts(
                self.group_count,
                self.in_channel_count,
                self.out_channel_count,
            ),
            _ => ConvGrouping::from_group_count(self.group_count),
        }
    }

    /// How each operand's buffer lies ([`ConvRoles::layouts`]), a row output strided where its rows
    /// are not contiguous or do not step evenly.
    fn layouts(&self) -> MatmulOperands<MatmulLayout> {
        let layouts = self.roles().layouts();
        let out = match layouts.out {
            MatmulLayout::Row if !self.out_steps_in_rows() => MatmulLayout::Strided,
            layout => layout,
        };
        MatmulOperands { out, ..layouts }
    }

    /// Whether the output's innermost axis is contiguous and its rows one step apart: a phase's rows
    /// lie a stride apart, and flattened positions cross every axis they flatten.
    fn out_steps_in_rows(&self) -> bool {
        let roles = self.roles();
        if roles.phasing != ConvPhasing::Whole {
            return false;
        }
        let Some(strides) = &self.out_strides else {
            return true;
        };
        let flattened = match roles.flatten {
            ConvFlatten::Unflattened => Vec::new(),
            ConvFlatten::Flattened => roles.flattened_dimensions(),
        };
        let axes = roles.unflattened(&roles.out_coordinates().collect::<Vec<_>>());
        let crossed: Vec<(usize, usize)> = axes
            .iter()
            .zip(strides)
            .filter(|(axis, _)| flattened.contains(axis))
            .map(|(&axis, &stride)| (self.extent(axis), stride))
            .filter(|&(extent, _)| extent > 1)
            .collect();
        let adjoin = |pair: &[(usize, usize)]| pair[0].1 == pair[1].0 * pair[1].1;
        strides.last() == Some(&1) && crossed.windows(2).all(adjoin)
    }

    /// How each operand's cells lie in its buffer: the input gathered by the window, and the
    /// weight and the input gradient gathered by the phases where a data backward is phased.
    fn sources(&self) -> MatmulOperands<OperandSource> {
        let phased = match self.roles().phasing {
            ConvPhasing::Whole => OperandSource::Direct,
            ConvPhasing::Strided(_) => OperandSource::Gathered,
        };
        MatmulOperands {
            lhs: OperandSource::Gathered,
            rhs: phased,
            out: phased,
        }
    }

    /// The dimensions [`P`] flattens, outermost first, each with its extent.
    fn flattened_extents(&self, roles: &ConvRoles) -> Vec<(Dimension, usize)> {
        (roles.flattened_dimensions().into_iter())
            .map(|dimension| (dimension, self.extent(dimension)))
            .collect()
    }
}

impl EstimatedProblem for ConvProblem {
    fn demand(&self) -> Work {
        // The data backward is the forward convolution of the gradient's shape over the input's.
        let gather = self.roles().gather;
        ConvCost {
            batch: self.batch_count,
            groups: self.group_count,
            channels_in: self.in_channel_count,
            channels_out: self.out_channel_count,
            spatial: self
                .spatial
                .iter()
                .map(|spatial_dim| {
                    let (input, out) = gather.window_ends(spatial_dim);
                    ConvCostDim {
                        input,
                        kernel: spatial_dim.tap_count,
                        out,
                    }
                })
                .collect(),
            bias_elems: match self.bias {
                ConvBias::Absent => 0,
                ConvBias::PerChannel => self.group_count * self.out_channel_count,
            },
            elems: MatmulGlobalElems {
                lhs: self.elements.lhs,
                rhs: self.elements.rhs,
                out: self.elements.out,
            },
        }
        .work()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::benchmarks::{Conv2dElement, Conv2dProblem};
    use crate::launch::ConvolutionArgs;
    use ConvolutionOperation::{BackwardData, BackwardWeight, Forward};

    /// The input is gathered by its window, and the weight and the input gradient by the phases
    /// only where a data backward is phased.
    #[test]
    fn a_phased_data_backward_gathers_every_operand() {
        use OperandSource::{Direct, Gathered};
        let sources = |operation, stride| {
            ConvProblem::from(&Conv2dProblem {
                input_shape: [2, 4, 10, 8],
                weight_shape: [4, 4, 3, 3],
                args: ConvolutionArgs {
                    stride: [stride; 2],
                    padding: [1; 2],
                    dilation: [1; 2],
                },
                operation,
                element: Conv2dElement::F32,
                bias: ConvBias::Absent,
            })
            .work_item()
            .sources
        };
        let whole = MatmulOperands {
            lhs: Gathered,
            rhs: Direct,
            out: Direct,
        };
        assert_eq!(sources(Forward, 2), whole);
        assert_eq!(sources(BackwardData, 1), whole);
        assert_eq!(sources(BackwardData, 2), MatmulOperands::all(Gathered));
    }

    /// A forward over a 3x3 window of 10 by 8 that states its extents.
    fn windowed_forward() -> ConvProblem {
        ConvProblem::from(&Conv2dProblem {
            input_shape: [2, 4, 10, 8],
            weight_shape: [4, 4, 3, 3],
            args: ConvolutionArgs {
                stride: [1; 2],
                padding: [1; 2],
                dilation: [1; 2],
            },
            operation: Forward,
            element: Conv2dElement::F32,
            bias: ConvBias::Absent,
        })
    }

    /// A window whose extents it yields has no mismatch.
    #[test]
    fn a_window_that_states_its_extents_has_no_mismatch() {
        assert_eq!(windowed_forward().window_mismatch(), None);
    }

    /// A window with no taps is named an empty kernel.
    #[test]
    fn a_window_with_no_taps_is_an_empty_kernel() {
        let mut problem = windowed_forward();
        problem.spatial[0].tap_count = 0;
        assert_eq!(problem.window_mismatch(), Some(ConvDecline::KernelEmpty));
    }

    /// A window that steps by nothing is named so.
    #[test]
    fn a_window_that_steps_by_nothing_is_named() {
        let mut problem = windowed_forward();
        problem.spatial[1].window.stride = 0;
        assert_eq!(problem.window_mismatch(), Some(ConvDecline::WindowStepZero));
    }

    /// An output longer than the window yields is named a forward extent.
    #[test]
    fn an_output_longer_than_the_window_yields_is_a_forward_extent() {
        let mut problem = windowed_forward();
        problem.spatial[0].out_cells += 1;
        assert_eq!(problem.window_mismatch(), Some(ConvDecline::ForwardExtent));
    }

    #[test]
    fn every_dimension_reads_back_as_the_measure_that_made_it() {
        for count in 1..=3 {
            let spatial = (0..count).flat_map(|dim| {
                [
                    ConvDimension::Out(dim),
                    ConvDimension::Tap(dim),
                    ConvDimension::Phase(dim),
                ]
            });
            let measures = [
                ConvDimension::Batch,
                ConvDimension::ChannelsOut,
                ConvDimension::ChannelsIn,
                ConvDimension::Groups,
                ConvDimension::Positions,
            ]
            .into_iter()
            .chain(spatial);
            for measure in measures {
                assert_eq!(
                    ConvDimension::from_dimension(measure.as_dimension()),
                    measure
                );
            }
        }
    }

    /// Each operation reads the batch, the channels and the spatial extents from the dims of its
    /// own operands: the data backward gathers the output gradient and writes the input's shape.
    #[test]
    fn extents_come_from_the_views_each_operation_states() {
        for operation in [Forward, BackwardWeight, BackwardData] {
            let problem = ConvProblem::from(&Conv2dProblem {
                input_shape: [2, 3, 10, 8],
                weight_shape: [5, 3, 3, 2],
                args: ConvolutionArgs {
                    stride: [1; 2],
                    padding: [0; 2],
                    dilation: [1; 2],
                },
                operation,
                element: Conv2dElement::F32,
                bias: ConvBias::Absent,
            });
            let spatial: Vec<_> = (problem.spatial.iter())
                .map(|spatial_dim| {
                    (
                        spatial_dim.gathered_cells,
                        spatial_dim.tap_count,
                        spatial_dim.out_cells,
                    )
                })
                .collect();
            let expected = match operation {
                BackwardData => [(8, 3, 10), (7, 2, 8)],
                Forward | BackwardWeight | ConvolutionOperation::ForwardTransposed => {
                    [(10, 3, 8), (8, 2, 7)]
                }
            };
            let channels = (
                problem.batch_count,
                problem.in_channel_count,
                problem.out_channel_count,
            );
            assert_eq!(channels, (2, 3, 5), "{operation:?}");
            assert_eq!(spatial, expected, "{operation:?}");
        }
    }

    /// Each constant is the label the measure made: `FIRST_SPATIAL` and three to a spatial dim.
    #[test]
    fn every_spatial_constant_is_the_label_its_measure_made() {
        for dim in 0..ConvDimension::MAX_SPATIAL_DIM_COUNT {
            let first = ConvDimension::FIRST_SPATIAL + 3 * dim as u8;
            assert_eq!(OUT[dim], Dimension(first), "out {dim}");
            assert_eq!(TAP[dim], Dimension(first + 1), "tap {dim}");
            assert_eq!(PHASE[dim], Dimension(first + 2), "phase {dim}");
        }
    }
}
