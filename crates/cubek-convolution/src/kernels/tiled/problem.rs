use super::{
    ConvDecline, ConvFlatten, ConvGather, ConvGrouping, ConvPhasing, ConvRoles, SpatialDim,
};
use crate::components::ConvolutionOperation;
use crate::definition::{ConvCost, ConvCostDim};
use crate::launch::SpatialWindow;
use cubecl::ir::ElemType;
use cubecl::tile::launch::Decline;
use cubecl::tile::layout::{ElemAlignment, PhysicalAxisMap};
use cubecl::tile::{Dimension, Projection, Space};
use cubecl::tune::Work;
use cubek_matmul::definition::{MatmulElems, MatmulGlobalElems};
use cubek_microkernel::matmul::{
    MatmulDestination, MatmulLayout, MatmulOperands, MatmulReading, MatmulRows, MatmulWorkItem,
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
/// Every cell one output reads: the kernel taps of every spatial dim and the input channels,
/// flattened into one contracted dimension ([`ConvFlatten::Window`]). Not a
/// [`SpatialWindow`], which is one dim's stride, padding and dilation.
pub const WINDOW: Dimension = Dimension(5);

/// How many spatial dims a convolution has.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpatialDimCount(pub usize);

/// What a dimension of the space measures: the one place that numbers the labels of the dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ConvDimension {
    Batch,
    ChannelsOut,
    ChannelsIn,
    Groups,
    /// The batch and the output positions flattened into one dimension.
    Positions,
    /// Every cell one output reads: the kernel taps of every spatial dim and the input channels,
    /// flattened. Distinct from [`SpatialWindow`], which is a dim's stride, padding and dilation.
    Window,
    /// The output dimension of a spatial dim.
    Out(usize),
    /// The tap dimension of a spatial dim, which the window slides along with its output dimension.
    Tap(usize),
    /// The phase of a strided spatial dim in a data backward: which of the stride's residues of the
    /// tap and of the input position a cell belongs to.
    Phase(usize),
}

impl ConvDimension {
    /// The label of the first spatial dimension, which follows the channel, batch, group,
    /// positions and window labels.
    const FIRST_SPATIAL: u8 = WINDOW.0 + 1;
    /// A spatial dim takes three labels: its out, tap and phase dimensions.
    const PER_SPATIAL_DIM: u8 = 3;
    /// The most spatial dims whose labels, the last tap dimension included, fit in a label.
    pub const MAX_SPATIAL_DIMS: usize =
        ((u8::MAX - Self::FIRST_SPATIAL) / Self::PER_SPATIAL_DIM) as usize;

    /// The dimension of this measure, the label [`Self::of`] reads back.
    pub const fn dimension(self) -> Dimension {
        match self {
            Self::Batch => B,
            Self::ChannelsOut => CO,
            Self::ChannelsIn => CI,
            Self::Groups => G,
            Self::Positions => P,
            Self::Window => WINDOW,
            Self::Out(dim) => Dimension(Self::FIRST_SPATIAL + Self::PER_SPATIAL_DIM * dim as u8),
            Self::Tap(dim) => {
                Dimension(Self::FIRST_SPATIAL + Self::PER_SPATIAL_DIM * dim as u8 + 1)
            }
            Self::Phase(dim) => {
                Dimension(Self::FIRST_SPATIAL + Self::PER_SPATIAL_DIM * dim as u8 + 2)
            }
        }
    }

    /// The measure of `dimension`, a label [`Self::dimension`] made.
    pub fn of(dimension: Dimension) -> Self {
        match dimension {
            B => Self::Batch,
            CO => Self::ChannelsOut,
            CI => Self::ChannelsIn,
            G => Self::Groups,
            P => Self::Positions,
            WINDOW => Self::Window,
            Dimension(label) if label >= Self::FIRST_SPATIAL => Self::of_spatial(label),
            _ => panic!("{dimension:?} is not a dimension of a convolution"),
        }
    }

    /// The `[out, tap]` dimension pair of each of `spatial_dims` spatial dims.
    pub fn spatial(spatial_dims: SpatialDimCount) -> impl Iterator<Item = [Dimension; 2]> {
        (0..spatial_dims.0).map(|dim| [Self::Out(dim).dimension(), Self::Tap(dim).dimension()])
    }
}

impl ConvDimension {
    /// The measure of a spatial `label`.
    fn of_spatial(label: u8) -> Self {
        let offset = label - Self::FIRST_SPATIAL;
        let dim = usize::from(offset / Self::PER_SPATIAL_DIM);
        match offset % Self::PER_SPATIAL_DIM {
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

/// A convolution of `groups` blocks of channels, each a convolution of its own, and at most one bias
/// value a channel, as the host describes it. Operands are read as a matmul's: the input is the lhs.
#[derive(Debug, Clone, PartialEq)]
pub struct ConvProblem {
    pub operation: ConvolutionOperation,
    pub batch: usize,
    /// The blocks of channels, one for an ungrouped convolution.
    pub groups: usize,
    /// The input channels of one group.
    pub channels_in: usize,
    /// The output channels of one group.
    pub channels_out: usize,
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
}

impl ConvProblem {
    /// The problem of `roles`' operation over operands whose shapes, as `roles` view them
    /// ([`ConvRoles::views`]), are `views`, summing in `dtypes`' registers.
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
        Self {
            operation: roles.operation,
            batch: extents.batch.read(&views),
            groups: extents.groups.map_or(1, |groups| groups.read(&views)),
            channels_in: extents.channels_in.read(&views),
            channels_out: extents.channels_out.read(&views),
            spatial: (0..window.len())
                .map(|dim| SpatialDim {
                    gathered: gathered[dim],
                    kernel: kernel[dim],
                    out: out[dim],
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
        }
    }

    /// This problem writing an output whose axes, as the roles view it, step by `strides`.
    pub fn with_out_strides(mut self, strides: Vec<usize>) -> Self {
        self.out_strides = Some(strides);
        self
    }

    /// This problem with its batch and output positions, or its window, flattened or not, as
    /// `flatten` says.
    ///
    /// # Errors
    ///
    /// [`ConvDecline::Unflattenable`] for flattened positions in a transposed forward or a phased
    /// data backward, or over one spatial dim, and for a flattened window in any operation but the
    /// forward.
    pub fn with_flatten(mut self, flatten: ConvFlatten) -> Result<Self, Decline> {
        let flattens = match self.operation {
            ConvolutionOperation::Forward | ConvolutionOperation::BackwardWeight => true,
            ConvolutionOperation::BackwardData => self.phasing() == ConvPhasing::Whole,
            ConvolutionOperation::ForwardTransposed => false,
        };
        let served = match flatten {
            ConvFlatten::Unflattened => true,
            ConvFlatten::Flattened => flattens && self.spatial.len() > 1,
            ConvFlatten::Window => self.operation == ConvolutionOperation::Forward,
        };
        if !served {
            return Err(ConvDecline::Unflattenable.into());
        }
        self.flatten = flatten;
        Ok(self)
    }

    /// The roles the operation gives the dimensions of the space.
    ///
    /// # Panics
    ///
    /// On a transposed forward, which [`ConvTensors`](super::ConvTensors) refuses before any
    /// problem is stated.
    pub fn roles(&self) -> ConvRoles {
        let windows: Vec<_> = self.spatial.iter().map(|dim| dim.window).collect();
        let roles = ConvRoles::of(self.operation, ConvGrouping::of(self.groups), &windows)
            .expect("a problem is stated by tensors that were checked");
        match self.flatten {
            ConvFlatten::Unflattened => roles,
            ConvFlatten::Flattened => roles.flattened(),
            ConvFlatten::Window => roles.window_flattened(),
        }
    }

    /// Whether the strided dims of this problem are split into phases.
    pub fn phasing(&self) -> ConvPhasing {
        ConvPhasing::of(
            self.operation,
            self.spatial.iter().map(|spatial_dim| spatial_dim.window),
        )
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
            ConvFlatten::Unflattened | ConvFlatten::Window => Vec::new(),
            ConvFlatten::Flattened => roles.flattened_dimensions(),
        };
        let axes = roles.unflattened(&roles.out_coordinates());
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
    pub fn extent(&self, dimension: Dimension) -> usize {
        let phasing = self.phasing();
        match ConvDimension::of(dimension) {
            ConvDimension::Batch => self.batch,
            ConvDimension::ChannelsOut => self.channels_out,
            ConvDimension::ChannelsIn => self.channels_in,
            ConvDimension::Groups => self.groups,
            ConvDimension::Positions => {
                self.batch * self.spatial.iter().map(|dim| dim.out).product::<usize>()
            }
            ConvDimension::Window => {
                self.channels_in * self.spatial.iter().map(|dim| dim.kernel).product::<usize>()
            }
            ConvDimension::Out(dim) if phasing.is_phased(dim) => self.spatial[dim].phased_out(),
            ConvDimension::Out(dim) => self.spatial[dim].out,
            ConvDimension::Tap(dim) if phasing.is_phased(dim) => self.spatial[dim].phased_taps(),
            ConvDimension::Tap(dim) => self.spatial[dim].kernel,
            ConvDimension::Phase(dim) => self.spatial[dim].window.stride,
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

    /// The input as the tiled contraction reads it, over [`ConvRoles::lhs`]: a channels last buffer,
    /// its channels split by group where the convolution is grouped, whose spatial dims are each
    /// addressed by an output dimension and a tap dimension. The data backward reads the gradient
    /// the other way round, at stride 1.
    pub fn input_projection(&self) -> Projection {
        let roles = self.roles();
        let spatial = roles.spatial().zip(&self.spatial).enumerate().map(
            |(dim, ([out, tap], spatial_dim))| match roles.phasing.is_phased(dim) {
                true => spatial_dim.phased_gradient_map(out, tap),
                false => roles.gather.map(&spatial_dim.window, out, tap),
            },
        );
        let groups = roles
            .grouping
            .dimensions()
            .iter()
            .map(|&dimension| PhysicalAxisMap::of(dimension));
        let channels = *roles
            .unflattened(&[roles.inner.lhs])
            .last()
            .expect("an input has a channel dimension");
        let maps: Vec<_> = [PhysicalAxisMap::of(B)]
            .into_iter()
            .chain(spatial)
            .chain(groups)
            .chain([PhysicalAxisMap::of(channels)])
            .collect();
        let projection = Projection::new(&roles.unflattened(&roles.lhs), &maps);
        match roles.flatten.merged_into() {
            None => projection,
            Some(into) => projection.flattened(into, &self.flattened_extents(&roles)),
        }
    }

    /// The dimensions the flattening merges ([`P`] or [`WINDOW`]), outermost first, each with its
    /// extent.
    fn flattened_extents(&self, roles: &ConvRoles) -> Vec<(Dimension, usize)> {
        (roles.flattened_dimensions().into_iter())
            .map(|dimension| (dimension, self.extent(dimension)))
            .collect()
    }

    /// The weight of a phased data backward over [`ConvRoles::rhs`], whose tap axes are each
    /// addressed by a tap dimension and a phase dimension where the dim is strided.
    pub fn phased_weight_projection(&self) -> Projection {
        let roles = self.roles();
        let taps = self.spatial.iter().enumerate().map(|(dim, spatial_dim)| {
            let tap = ConvDimension::Tap(dim).dimension();
            match roles.phasing.phase(dim) {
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
            let out = ConvDimension::Out(dim).dimension();
            match roles.phasing.phase(dim) {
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
        Projection::new(&roles.free.in_order(), &maps)
    }

    /// The value of each tap map's launch coefficient ([`SpatialDim::phased_tap_map`]), the stride
    /// of each dim with a ragged phase, in the order of the weight's axes.
    pub fn phased_tap_strides(&self) -> Vec<u32> {
        let phasing = self.phasing();
        (self.spatial.iter().enumerate())
            .filter(|&(dim, spatial_dim)| phasing.is_phased(dim) && spatial_dim.has_ragged_taps())
            .map(|(_, spatial_dim)| spatial_dim.window.stride as u32)
            .collect()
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

impl EstimatedProblem for ConvProblem {
    fn demand(&self) -> Work {
        // The data backward is the forward convolution of the gradient's shape over the input's.
        let gather = self.roles().gather;
        ConvCost {
            batch: self.batch,
            groups: self.groups,
            channels_in: self.channels_in,
            channels_out: self.channels_out,
            spatial: self
                .spatial
                .iter()
                .map(|spatial_dim| {
                    let (input, out) = gather.window_ends(spatial_dim);
                    ConvCostDim {
                        input,
                        kernel: spatial_dim.kernel,
                        out,
                    }
                })
                .collect(),
            bias_elems: match self.bias {
                ConvBias::Absent => 0,
                ConvBias::PerChannel => self.groups * self.channels_out,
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

    /// A data backward flattens unphased only: a strided one reads its gradient by phases.
    #[test]
    fn a_phased_data_backward_does_not_flatten() {
        let problem = |stride| {
            ConvProblem::from(&Conv2dProblem {
                input_shape: [2, 4, 10, 8],
                weight_shape: [4, 4, 3, 3],
                args: ConvolutionArgs {
                    stride: [stride; 2],
                    padding: [1; 2],
                    dilation: [1; 2],
                },
                operation: BackwardData,
                element: Conv2dElement::F32,
                bias: ConvBias::Absent,
            })
        };
        assert!(problem(1).with_flatten(ConvFlatten::Flattened).is_ok());
        assert_eq!(
            problem(2).with_flatten(ConvFlatten::Flattened).err(),
            Some(ConvDecline::Unflattenable.into())
        );
    }

    /// A flattened window is a forward's alone: every backward declines it by name.
    #[test]
    fn a_backward_does_not_flatten_its_window() {
        let problem = |operation| {
            ConvProblem::from(&Conv2dProblem {
                input_shape: [2, 3, 10, 8],
                weight_shape: [4, 3, 3, 3],
                args: ConvolutionArgs {
                    stride: [1; 2],
                    padding: [1; 2],
                    dilation: [1; 2],
                },
                operation,
                element: Conv2dElement::F32,
                bias: ConvBias::Absent,
            })
        };
        assert!(problem(Forward).with_flatten(ConvFlatten::Window).is_ok());
        for operation in [BackwardWeight, BackwardData] {
            assert_eq!(
                problem(operation).with_flatten(ConvFlatten::Window).err(),
                Some(ConvDecline::Unflattenable.into()),
                "{operation:?}"
            );
        }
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
                ConvDimension::Window,
            ]
            .into_iter()
            .chain(spatial);
            let mut labels = Vec::new();
            for measure in measures {
                assert_eq!(ConvDimension::of(measure.dimension()), measure);
                labels.push(measure.dimension().0);
            }
            labels.sort_unstable();
            labels.dedup();
            assert_eq!(labels.len(), 6 + 3 * count);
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
                .map(|spatial_dim| (spatial_dim.gathered, spatial_dim.kernel, spatial_dim.out))
                .collect();
            let expected = match operation {
                BackwardData => [(8, 3, 10), (7, 2, 8)],
                Forward | BackwardWeight | ConvolutionOperation::ForwardTransposed => {
                    [(10, 3, 8), (8, 2, 7)]
                }
            };
            let channels = (problem.batch, problem.channels_in, problem.channels_out);
            assert_eq!(channels, (2, 3, 5), "{operation:?}");
            assert_eq!(spatial, expected, "{operation:?}");
        }
    }
}
