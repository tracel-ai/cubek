//! A forward convolution stated by its extents and elements alone, for a caller that decides
//! whether to run it before it has buffers.

use super::{
    ChannelAxis, ConvBias, ConvChannelOperands, ConvDecline, ConvGrouping, ConvProblem, ConvRoles,
    LoneChannelKind, SpatialDimCount, ViewOrder,
};
use crate::components::ConvolutionOperation;
use crate::launch::{SpatialExtent, SpatialWindow, TapCount};
use cubecl::ir::ElemType;
use cubecl::tile::launch::Decline;
use cubecl::tile::layout::ElemAlignment;
use cubecl::zspace::striding::row_major_contiguous_strides;
use cubek_matmul::definition::MatmulElems;
use cubek_microkernel::matmul::{MatmulOperand, MatmulOperands};

/// One spatial dim of a stated forward.
#[derive(Debug, Clone, Copy)]
pub struct ConvSpatialStatement {
    pub input_cell_count: usize,
    pub tap_count: usize,
    pub window: SpatialWindow,
}

/// What a stated forward adds to each cell's sum.
#[derive(Debug, Clone, Copy, Default)]
pub struct ConvTermStatement {
    /// The element of the bias, one value for each output channel, where there is one.
    pub bias: Option<ElemType>,
}

/// A forward convolution over dense, channels last tensors at their buffers' starts, the weight
/// `[group_count * out_channel_count, taps.., in_channel_count]` and the output of the extent
/// each window yields.
#[derive(Debug, Clone)]
pub struct ConvForwardStatement {
    pub batch_count: usize,
    pub group_count: usize,
    /// The input channels of one group.
    pub in_channel_count: usize,
    /// The output channels of one group.
    pub out_channel_count: usize,
    pub spatial: Vec<ConvSpatialStatement>,
    pub terms: ConvTermStatement,
    /// The elements of the input, the weight and the output, and the one summed in.
    pub dtypes: MatmulElems,
}

/// The axes of one dense operand, no buffer behind them.
pub struct DenseAxes {
    pub shape: Vec<usize>,
    pub strides: Vec<usize>,
}

impl DenseAxes {
    /// The contiguous axes of `shape`.
    ///
    /// # Errors
    ///
    /// [`ConvDecline::ExtentOverflow`], where the strides or the size of `shape` overflow, an
    /// empty one included.
    pub fn new(shape: Vec<usize>) -> Result<Self, ConvDecline> {
        (shape.iter())
            .try_fold(1usize, |count, &extent| count.checked_mul(extent.max(1)))
            .ok_or(ConvDecline::ExtentOverflow)?;
        let strides = row_major_contiguous_strides(&shape).to_vec();
        Ok(Self { shape, strides })
    }

    pub fn alignment(&self) -> ElemAlignment {
        ElemAlignment::new(&self.shape, &self.strides)
    }
}

impl DenseAxes {
    /// These axes with the channels on `axis` cut by group where `grouping` is grouped.
    fn split(&self, axis: ChannelAxis, grouping: ConvGrouping) -> Self {
        let (shape, strides) = match grouping {
            ConvGrouping::Grouped(group_count) => {
                axis.split(&self.shape, &self.strides, group_count)
            }
            ConvGrouping::Whole | ConvGrouping::Depthwise => {
                (self.shape.clone(), self.strides.clone())
            }
        };
        Self { shape, strides }
    }

    /// These axes listed in `order`.
    fn viewed(
        &self,
        order: ViewOrder,
        spatial_dims: SpatialDimCount,
        grouping: ConvGrouping,
    ) -> Self {
        Self {
            shape: order.view(spatial_dims, grouping, &self.shape),
            strides: order.view(spatial_dims, grouping, &self.strides),
        }
    }
}

impl ConvForwardStatement {
    /// The problem dense tensors of this statement state.
    ///
    /// # Errors
    ///
    /// A [`ConvDecline`](super::ConvDecline) reason, whatever the device.
    pub(crate) fn problem(&self) -> Result<ConvProblem, Decline> {
        self.problem_with(LoneChannelKind::Contracted)
    }

    /// [`problem`](Self::problem) run depthwise at one channel too.
    ///
    /// # Errors
    ///
    /// A [`ConvDecline`](super::ConvDecline) reason, whatever the device.
    pub(crate) fn per_channel_problem(&self) -> Result<ConvProblem, Decline> {
        self.problem_with(LoneChannelKind::PerChannel)
    }
}

impl ConvForwardStatement {
    /// [`problem`](Self::problem) with a lone channel run as `lone_channel` says.
    fn problem_with(&self, lone_channel: LoneChannelKind) -> Result<ConvProblem, Decline> {
        ConvProblem::check_sum_element(&self.dtypes)?;
        let operation = ConvolutionOperation::Forward;
        let windows: Vec<_> = (self.spatial.iter())
            .map(|dim| dim.window.canonical())
            .collect();
        let [input, weight, out] = self.operands()?;
        let channels = ConvChannelOperands::of(operation)?;
        let shapes = MatmulOperands {
            lhs: &input.shape[..],
            rhs: &weight.shape[..],
            out: &out.shape[..],
        };
        let grouping = channels.grouping_with(lone_channel, &shapes)?;
        let roles = ConvRoles::of(operation, grouping, &windows)?;
        let spatial_dims = SpatialDimCount(windows.len());
        let input = input.split(roles.channels.axis(MatmulOperand::Lhs), grouping);
        let weight = weight
            .split(roles.channels.axis(MatmulOperand::Rhs), grouping)
            .viewed(roles.rhs_order, spatial_dims, grouping);
        let out = out
            .split(roles.channels.axis(MatmulOperand::Out), grouping)
            .viewed(roles.out_order, spatial_dims, grouping);
        let bias = match self.terms.bias {
            Some(_) => ConvBias::PerChannel,
            None => ConvBias::Absent,
        };
        let problem = ConvProblem::from_views(
            &roles,
            &windows,
            MatmulOperands {
                lhs: input.shape.clone(),
                rhs: weight.shape.clone(),
                out: out.shape.clone(),
            },
            &self.dtypes,
            MatmulOperands {
                lhs: input.alignment(),
                rhs: weight.alignment(),
                out: out.alignment(),
            },
            MatmulOperands::all(0),
            bias,
        )
        .with_out_strides(out.strides);
        problem.check_extents(&out.shape)?;
        self.with_terms(problem)
    }
}

impl ConvForwardStatement {
    /// The input, the weight and the output in their own layouts.
    ///
    /// # Errors
    ///
    /// [`ConvDecline::ExtentOverflow`].
    fn operands(&self) -> Result<[DenseAxes; 3], ConvDecline> {
        let cells = |dim: &ConvSpatialStatement| match dim.window.stride {
            // No window steps by zero, which the extents' check names.
            0 => Ok(0),
            _ => (dim.window)
                .checked_output(SpatialExtent(dim.input_cell_count), TapCount(dim.tap_count))
                .ok_or(ConvDecline::ExtentOverflow),
        };
        let channel_total = |channel_count: usize| {
            (self.group_count.checked_mul(channel_count)).ok_or(ConvDecline::ExtentOverflow)
        };
        let filter_count = channel_total(self.out_channel_count)?;
        let out_cells = (self.spatial.iter())
            .map(cells)
            .collect::<Result<Vec<_>, _>>()?;
        let input = [self.batch_count]
            .into_iter()
            .chain(self.spatial.iter().map(|dim| dim.input_cell_count))
            .chain([channel_total(self.in_channel_count)?]);
        let weight = [filter_count]
            .into_iter()
            .chain(self.spatial.iter().map(|dim| dim.tap_count))
            .chain([self.in_channel_count]);
        let out = [self.batch_count]
            .into_iter()
            .chain(out_cells)
            .chain([filter_count]);
        Ok([
            DenseAxes::new(input.collect())?,
            DenseAxes::new(weight.collect())?,
            DenseAxes::new(out.collect())?,
        ])
    }

    /// `problem` with the bias checked.
    fn with_terms(&self, problem: ConvProblem) -> Result<ConvProblem, Decline> {
        let Some(element) = self.terms.bias else {
            return Ok(problem);
        };
        if problem.roles().grouping.is_depthwise() {
            return Err(ConvDecline::Depthwise.into());
        }
        if element != problem.elements.out {
            return Err(ConvDecline::BiasElement.into());
        }
        Ok(problem)
    }
}

#[cfg(test)]
mod tests;
